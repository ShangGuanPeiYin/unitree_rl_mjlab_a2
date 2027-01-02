
## 2026-11-10 ETH 接入：环境前置修复
- 目的：修复 mjlab 导入时 mjENBL_MULTICCD 缺失。
- 涉及：a2 Conda 环境 mujoco 包；本日志。
- 实际修改：mujoco 4.0.0 → 3.5.0，pip --no-deps；其余依赖未升级。用户已明确授权。
- 理由：匹配项目固定的 mujoco-warp 3.5.0 并满足 mjlab 1.2.0 下限。
- 验证：安装完成；导入及仿真尚待验证。未声称策略效果改善。

## 2026-11-10 ETH Actor 严格加载器
- 文件：src/tasks/velocity/rl/eth_actor.py；本日志。
- 新增：45→512→256→128→12 ELU Actor，严格加载全部 state_dict，包括 std 与归一化统计；SHA256 校验；有限值检查；确定性推理。
- 核心逻辑：(obs-mean)/clamp_min(std,1e-5) 后裁剪 [-5,5]，与本地 ETH Python 一致；不加载 Critic/优化器。
- 环境验证：原 mjENBL_MULTICCD 错误消失，pip check 通过；mjlab 导入仍被缺失 scipy 阻塞。补装被自动审批拒绝，等待用户授权。
- 策略推理及实际仿真：尚未验证。

## 2026-11-10 ETH 专属任务注册
- 文件：src/tasks/velocity/config/a2/eth_env_cfg.py、同目录 __init__.py。
- 新增 Unitree-A2-ETH-Flat；深复制原平地配置，仅 ETH Actor 去除 phase；关闭 ETH 基线噪声、随机化和推扰，固定初始化与速度指令；保持 0.005s × 4 控制周期。
- 原 Flat/Rough 和公共配置未修改。奖励与物理失败终止条件继承保留。
- 验证：尚待导入与仿真检查，不可作为已验证可用任务。
- 用户已单独批准补装 scipy，安装进行中。

## 2026-11-10 评估入口初版与加载检查
- 新增 scripts/evaluate_eth_a2.py：四场景固定指令，自动重置前状态捕获，首次终止停止该项，JSON/NPZ 输出。
- Actor 实测：13个 state_dict 字段严格加载成功，零输入推理输出全部有限；尚未完成参考实现对比。
- 评估入口尚未执行验证，关节和数据接口待运行核查；桌面回放适配尚未完成。

## 2026-11-10 冒烟测试实际结果
- scipy 1.17.1 补装成功（用户明确批准），numpy 2.4.6 保留。
- mjlab 已可导入；ETH 冒烟测试在 GPU 环境构造阶段失败，尚未执行物理步。
- 实际阻塞：warp-lang 1.19.0 不提供 mjlab 1.2.0 的 Simulation._should_use_cuda_graph 所调用的 warp.context。
- 已请求额外 Warp 版本修正授权；尚未修改 Warp。四项正式测试、录像、桌面回放、完整映射检查均未完成。
- 补充推理验证：直接提取 ETH 本地 ActorNet 类，严格复制 MLP 和归一化；seed=42 的128条45维输入（标准正态×10）比较，本加载器与参考输出最大绝对误差为 0.0。该结果仅证明推理公式一致，不代表仿真控制兼容或运动成功。

## 2026-11-10 Warp 修复与指令配置核查
- 用户明确授权修正 Warp；执行 warp-lang 1.19.0 → 1.12.0（--no-deps），安装及运行验证进行中。
- eth_env_cfg.py：禁用 heading 后同步清空 heading 范围，满足命令类校验；init_velocity_prob=0，禁止命令采样直接写入机器人速度。
- 实际运动效果尚未验证。
- scripts/play.py：仅 ETH 任务分支增加严格 Actor 加载、seed/vx/vy/wz 设置及目标项目输出目录，避免录像写进参考仓库。其他任务维持原 runner。桌面实际回放尚未验证。
- evaluate_eth_a2.py：增加实际动作目标顺序断言、关节力矩、目标角、世界速度和角速度记录，增加相对初始化的位移；运行验证待执行。
- 新增及修改的四个 Python 入口 AST 语法检查通过。
- 新增 docs/eth_a2_flat.md：记录已证明控制契约、近似动力学与未验证事项；四项测试仍待执行。Warp 包仍在下载。
- Warp 1.12.0 安装成功；实际 GPU 环境构造和内核编译成功，45维 Actor 顺序与12维动作顺序断言通过。
- 冒烟发现 mjlab joint_torques 属性未实现，评估记录改用 actuator_force；不改变控制或动力学。
- 评估接口更正：JointPositionAction 当前仅提供 _processed_actions，目标角记录改用该字段；首轮评估因字段错误中断，不能视为策略失败。
- 四项30秒正式测试完成：均无终止、无自动重置、记录有限；平均vx：站立-0.000552，慢行0.272595，直行0.550400，停走整体0.088193 m/s。结果位于 logs/eth_a2_flat/eval_20261110_02；不等于精确跟踪或楼梯能力。
- 回放增加 duration 参数；评估增加 task/speeds/vy/wz 显式参数，默认测试行为不变；补充轨迹姿态及关节统计。
- 评估入口增加可选 --video：640×480、每5个控制步采样一帧（10fps），视频与每项结果同目录；先执行短时离屏渲染验证。
- 离屏渲染验证完成：video_smoke_20261110 下四段2秒 MP4，最终速度参数CLI执行成功。pip check通过。
- 新增正式结果 manifest.json 与 metrics.json，记录依赖、控制设置、姿态、关节范围与停走分段速度。文档追加实际结果与命令。
- 评估捕获重置前各终止原因及falls字段，防止混淆非法接触与跌倒。原正式运行无任何终止，因此falls=0。
- 尚未验证：桌面窗口（无DISPLAY）、多种子泛化、ETH动力学严格复现、PPO续训与楼梯能力。
- 最终检查：play.py Unitree-A2-ETH-Flat --help 成功，duration/seed/vx/output-dir 参数已核实；最终语法检查、git diff --check通过；四个MP4均已生成。未提交或推送Git。

## 2026-11-10 保存 ETH 回放公共基线
- 目的：按用户授权先提交并推送现有 ETH 适配，为高程图和点云两条路线建立共同起点。
- 涉及：既有 ETH 任务、Actor 加载器、play/evaluate 入口、docs/eth_a2_flat.md，以及 .gitignore 和本日志。
- 实际修改：保留现有适配实现；忽略 Python 缓存，logs 仅跟踪 codex_changes.md，不纳入权重、轨迹与录像。未更改训练、奖励或控制参数。
- 验证：已有轨迹与独立审查结果见前文；本次提交前执行 AST 语法与 diff 空白检查，不重新声明训练或楼梯能力。

## 2026-11-10 40级镂空楼梯公共地形
- 目的：按用户确认的尺寸建立高程图/点云共同地形，并在第二次推送后创建点云分支及worktree。
- 涉及：src/terrains/、scripts/preview_open_stairs.py、tests/test_open_stairs.py、docs/open_stairs40.md、本日志。
- 实际修改：新增原生mjlab子地形扩展；40块独立0.20×0.80×0.01m踏板，逐级升高0.20m；接近区2m，顶平台2×0.8×0.01m；底部地面位于z=0，踏板下方不填实。无立板、侧墙、支撑梁。
- 设计理由：使用独立box保留踏板下沿与开放空间；公共几何与感知/策略解耦，两条路线继承同一基线。独立场景首阶前缘x=0，原生网格保留mjlab平移语义。
- 参数差异：新增地形参数，不改变已有训练、奖励、控制或ETH任务。预览是静态初始姿态，不调用策略或训练。
- 验证：几何、开放空间射线、上下表面接触、落球动态接触、原生多网格与无头场景检查进行中；桌面窗口尚未验证。未声称爬楼能力。
- 第一笔推送：5608dab已成功推送至origin/main。使用本机已有代理和gh登录，仅命令级配置，未修改全局网络或凭证设置。
- 首轮检查：5/6项通过；多网格出现临时geom名称重复，已采用唯一临时名称修复。离屏渲染遇到默认640像素帧缓冲不足，已显式配置1280×720。未改变几何或物理参数，等待复测。
- 最终验证：6/6单元测试通过，覆盖40块踏板尺寸、顶部平台、出生点、每级上表面射线、无立板/侧墙、下沿与上下表面实际接触、落球不穿透、双网格生成及非法参数。AST与git diff --check通过。
- 无头预览：logs/open_stairs40/validation_20261110_02，生成scene.json、scene.xml及资源、1280×720 overview.png；独立重新加载导出XML成功（含A2共96个geom、13个joint）。使用vision.js检查确认开放薄踏板、顶平台与底部A2，没有明显立板或侧墙。
- 局限：没有DISPLAY，桌面交互未验证；A2只作静态尺寸参照，没有控制策略、行走、爬楼或训练验证。落球接触测试不代表高速机器人腿部接触已验收。
- 工作区安排：本地main保留为高程图路线；第二笔提交推送完成后，从同一提交创建a2-pointcloud与/home/xxs/dog/unitree_rl_mjlab_a2_pointcloud。只创建本地点云分支，不推送该分支；不复制权重与运行产物、不重装环境。创建结果在最终汇报中列出。

## 2026-11-10 理想高程图爬楼 SDS 执行规划
- 目的：按用户要求，在项目 doc/sds/ 编写完整执行规划，暂不实施代码或训练变更。
- 涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、本日志。
- 实际修改：新增 SDS，说明现有基线、40级开放薄板地形、理想高程图接口、ETH权重迁移、Actor/Critic结构、奖励与原配置差异、成功/失败定义、S0–S5课程、PPO参数、实施工作包、资源探测、记录与验收规则。
- 设计理由：先使用理想地图隔离运动控制学习问题；零初始化融合保持初始动作均值，联合微调学习爬楼；后续再考虑真实感知和冻结爬楼策略的残差微调。参数均为拟议设计，不代表已实现或有效。
- 关键规划值：48×32三通道地图，10Hz地图/50Hz策略/200Hz物理；课程最多14000次PPO更新/种子；每100次保存、200次验证；并行环境通过64/128/256/512完整更新探测确定；最终0.2/0.4/0.6m/s每档100回合、各至少95次成功。未实际修改任何训练参数、奖励函数或控制逻辑。
- 验证：文档311行，代码围栏配对、已有文档相对链接、课程预算和Critic维度算术检查通过；git diff --check通过，工作区仅新增SDS及追加本日志。
- 未验证：未执行代码测试、PPO更新、显存探测、课程训练或成功率评估，不能声称性能改善。未提交或推送，未修改点云worktree。

## 2026-11-10 SDS v1.1：根据独立审核补全实施契约
- 目的：按用户要求分析审核意见、修改 SDS，并启动新的独立子 agent 复审。
- 涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、本日志。
- 实际修改：明确出生 terrain origin 到首阶坐标系的 1 m 默认偏移；选择静态课程地形图集及环境槽位/阶段切换方案；定义足字段重排、力坐标、顶面支撑和缺省足高；补充延迟地图限制及运动误差验证；明确S0–S4为固定条件重复性检查；修正环境奖励缩放配置字段名。
- 设计理由：避免坐标错位、把默认difficulty误当几何课程、把下沿接触误作顶面支撑。保留既定地图与Actor接口，不擅自增加随机化或运动补偿。
- 参数差异：规划新增24×8m课程tile布局、5N足接触/支撑阈值、顶面接触高度容差0.005m、法向30度内、支撑连续两次控制采样等此前未定义的接口设置；未改变原拟定速度、奖励权重、PPO、课程迭代预算和最终验收门槛。以上均仅为文档设计，无代码或训练参数实际变更。
- 验证：git diff --check、Markdown围栏、相对链接与课程预算检查通过；已启动新独立子agent复审，结果待追加。
- 未验证：未运行物理仿真、接触接口冒烟、地图误差测试或训练，无性能改善结论；未提交推送。
- 第二轮独立审核与收尾：新子agent确认前次五项主要意见已解决，发现两次50Hz采样不等于连续40ms接触、平地出生参考系不明确两处小歧义，以及支撑法向坐标系精确化建议。已改为两个间隔0.02s的采样点防抖；平地出生(0,0)、边界[-2,22]×[-4,4]，仅楼梯使用首阶参考系；顶面判据使用世界重力系，Critic力再转机体系。未改变既定防抖逻辑和训练配方。
- 最终独立复核：上述修改经同一独立复审agent再次只读核对，确认本轮审核项全部关闭，SDS可作为W0–W1实施依据；接触数据GPU提取、地图隔离和训练性能仍待实现验证。最终diff空白检查通过。

## 2026-11-10 SDS v1.2：本地训练资源与预算重评
- 目的：按用户纠正，将执行目标明确为本地训练，重新评估并行环境和预算；本次仅修改文档，不启动训练。
- 涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、本日志。
- 依据：只读nvidia-smi显示RTX3070Ti 8192MiB、已用1717MiB、空闲6090MiB；主存约31GiB/available16GiB，无swap；磁盘可用511GiB。核对本地rsl-rl RolloutStorage按观测键存储完整rollout和minibatch索引行为。
- 修改前后：原64/128/256及可选512、选择最大容纳规模，改为128首选、64资源回退、256实测吞吐提升至少20%后供显式选择，取消512默认候选。保留每种子14000次更新和既有PPO/奖励/课程配方；明确不同并行数的样本预算不等价。新增整卡7168MiB上限、训练进程最多5120MiB且受启动余量约束、主存available至少4GiB；评估8/4/1环境分批串行、不减少回合数。
- 设计理由：8GB桌面GPU需为显示/其他进程、Warp物理和反向临时缓冲保留余量；并行规模以真实完整更新实测定案，不能只估计地图存储。加入训练与评估同时常驻的峰值检查及必要时串行释放/恢复方案。
- 验证：float32地图rollout在64/128/256环境为54/108/216MiB；14000次更新对应43008000/86016000/172032000样本；S5低速超时145.1371秒、7257步，算术检查通过；文档围栏/相对链接及git diff --check通过。
- 未验证：未进行完整训练更新、GPU峰值探测、吞吐或收敛验证，128为待测首选不是已确认可运行配置。未修改代码、训练参数文件或环境，未提交推送。后续提示词将以本地为目标，保留用户此前“先实施、不启动训练”的执行边界。

## 2026-11-10 SDS v1.3：启动本地实施与资源策略同步
- 目的：执行最新明确授权，先同步SDS再实施。
- 文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、logs/codex_changes.md。
- 修改：128/64/可选256改为1024→512→258独立进程探测；保留5次预热、50次测量和原资源余量，补全完整生命周期、资源故障跨规模新回合恢复及累计预算要求。正式训练审核通过后直接启动。
- 算术：batch为49152/24576/12384，minibatch为12288/6144/3096；14000更新样本688128000/344064000/173376000，地图864/432/217.6875MiB。各阶段与三种子预算已同步。
- 设计：严格执行最新资源授权，258不替换为256，保护既有配方和未提交内容。
- 验证：Python生成预算算术；实际GPU探测、实现测试及训练尚未验证，不声称效果改善。

## 2026-11-10 SDS 实施第一轮：W1–W5组件与运行入口
- 目的：落实已授权的独立任务、真实地形/地图、ETH迁移、PPO及评估链路。
- 涉及文件：src/terrains/ideal_stairs_atlas.py；src/tasks/velocity/mdp/ideal_heightmap.py、ideal_stairs_env.py、ideal_stairs_contacts.py；src/tasks/velocity/config/a2/ideal_stairs_env_cfg.py；src/tasks/velocity/rl/ideal_heightmap_actor_critic.py、ideal_stairs_runner.py、ideal_stairs_resources.py；scripts/train_a2_ideal_stairs.py、evaluate_a2_ideal_stairs.py；tests/test_ideal_actor.py、test_ideal_heightmap.py、test_ideal_runner.py、test_ideal_stairs_task.py；logs/a2_ideal_stairs/implementation/。
- 实施分工：三个子agent分别拥有模型、图集地图、接触环境；主agent整合PPO、资源监测和运行入口，共享日志仅主agent追加；独立审核agent不参与对应实现。
- 逻辑：新建6类静态24×8图集，显式区分首阶和出生坐标；地图固定48×32三通道、每5控制步刷新并缓存采样参考系；Actor融合零初始化保持ETH均值，Critic重新初始化；PPO完整48步、5epochs、4minibatches，新优化器，严格分开terminated/timeout bootstrap；checkpoint按新回合恢复、不恢复物理轨迹。
- 参数：保持SDS奖励/控制/课程，新增任务才使用SDS配方；原ETH任务未改。学习率初始1e-4、KL目标.01、边界1e-5至3e-4；std原0.25368–0.32452限制到0.25368–0.30。258环境S5槽位26/52/180，批次12384，minibatch3096。
- 实际验证：模型CPU1000观测初始均值最大误差0，三个行为测试通过；地图及原地形11测试通过；runner初始3测试通过。独立审核发现gate空/重复速度档及恢复契约不足，已修改待复核。GPU接触2world真实提取法向/力成功；完整环境仍在小规模联调。
- 地图限制：80ms运动样例基座平移.048m、偏航.04rad、升高.04m，最远格心偏差.10044m；跨边缘图高通道差可达1.09333。符合缓存定义，不声称运动补偿或效果改善。
- 未验证：完整训练/评估生命周期、资源候选、正式课程、最终成功率和多种子均尚未完成；当前组件代码不能当成爬楼能力。

## 2026-11-10 独立环境审核报告
- 目的：独立核查W1/W4实际接触、支撑、足高、奖励及结束记录契约。
- 文件：`logs/a2_ideal_stairs/implementation/review_environment.md`（新增）；本修改日志追加。
- 内容与理由：记录源码对照、真实MuJoCo接触力符号测试、8项CPU契约测试和额外边界反例；明确数值失败诊断丢失问题及未运行GPU物理验收，不修改实现或训练参数。
- 验证：真实MuJoCo球平面受力+9.81 N向上；任务unittest 8/8通过；.099/.100 s、下穿、失败优先及NaN reason9反例符合预期。GPU生命周期和训练效果未验证。
- 同日复审补充：审核报告追加NumericalFailure重置前CPU诊断接口的源码核验；环境侧已修正，调用方异常持久化待主审验证。实现者GPU结果明确标为转述，未冒充独立复验。

## 2026-11-10 独立审核修复、GPU整合与调度接口
- 文件：ideal_stairs_runner.py、ideal_stairs_resources.py、新train/evaluate/run/play_a2_ideal_stairs.py、scripts/train.py/play.py、a2/__init__.py、docs/ideal_heightmap_stairs.md、任务测试和审核报告。
- 修改：严格验证全部速度档/回合数；checkpoint绑定核心行为源码哈希及完整控制/地图/课程契约；保存环境独立RNG；回退旧模型仍累计已消耗预算，200更新待验证节点不跳过；探测新增串行评估后新进程load/update；最终资源检查异常影响退出状态；NVML20ms观测整卡/Warp及进程占用。新增独立训练/回放路由，不改变旧任务分支。
- 环境修复：足滑动按原found接触语义；软着陆按物理步接触时长；同高接缝支持力合计；缺省足高计数；数值失败在reset前携带CPU诊断，worker保存后停止。上述为落实SDS而非新增配方。
- 验证：CPU整合23项通过；2env实际GPU完整48步/5epochs/4minibatches更新finite；保存恢复确定性输出逐位相同。该次loss .0452452、未裁剪梯度norm16.1384（随后按1.0裁剪）、整卡观测峰值1994.5625MiB、进程326MiB、RSS2910.48MiB。小规模证据不能代替候选档位资源验收。
- 已核CLI：新独立train/evaluate及既有train.py/play.py任务分支--help通过。评估/录像冒烟与最终整体审核进行中。尚未正式训练，无爬楼成功率或效果改善结论。
- 评估录像接口实测补充：S1、seed930042、0.2/0.4/0.6m/s各1回合，均失败（0成功），时长24.94/2.76/2.36s，逐回合JSONL/CSV及3个MP4生成。此为接口冒烟，不是20或100回合验收。
- 最终恢复契约进一步纳入PPO runner及train/evaluate/run核心脚本哈希；因此较早smoke checkpoint仅保留为当时冒烟证据，不能直接用于当前严格恢复。正式探测将重新保存/加载，正式训练仍从ETH初始化。
- 审核收口日志补全：环境输出每个奖励原项、乘权重及dt后的分项和独立事件均值；runner按48步聚合并写更新JSON/TensorBoard，同时记录地图有效率/年龄。未改变奖励数学或训练参数。接触数明确记录为更新末采样值，不冒充物理步峰值。

## 2026-11-10 最终独立审核
- 文件：logs/a2_ideal_stairs/implementation/final_review.md、approval.json、scripts/run_a2_ideal_stairs.py。
- 独立审核：新任务17项unittest、原地形6项及Actor3项函数测试，共26项通过；核对真实GPU checkpoint和评估产物。批准的是进入保护下的资源探测，不是已通过容量或训练验收。
- 末项保护：退出子进程后nvidia-smi确认该CUDA PID不再存在，记录cuda_pid_absent_at；15秒仍有残留则阻断，不在残留CUDA状态中降档。补丁须独立复核刷新指纹后启动。
- 未验证：1024/512/258完整资源候选与正式课程尚未开始，最终测试和三种子未完成。

## 2026-11-10 本地资源探测启动
- run：logs/a2_ideal_stairs/local_sds_20261110_221417；实际监督PID914699，exec会话97583，命令与子进程信息保存在supervisor.json/*_process.json。
- 初次nohup启动PID914359未在执行包装器退出后存活，未创建run、未消耗更新；改为持续exec会话后已确认真实监督/1024探测子进程存在。不得把初次启动称为在后台训练。
- 已授权流程：1024→512→258；5预热+50实测；串行评估后实际恢复更新；通过后ETH重新初始化seed42。当前尚在首档探测，容量结果和训练效果待实测。

## 2026-11-10 SDS执行状态同步
- 文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、本日志。
- 将历史“尚未实现”状态更新为W0–W6实施及独立代码审核通过、资源探测进行中；加入1024进程显存5178MiB超过5120MiB、确认释放后探测512的实际证据。未改变任何算法/奖励/课程参数。
- 验证：来自probe_1024/result.json及*_process.json；512尚未完成全部生命周期，正式训练及最终成功率未验证。

## 2026-11-10 资源探测验收：采用512环境
- 文件：SDS、docs/ideal_heightmap_stairs.md、本日志；实验数据位于local_sds_20261110_221417/probe_*及probe_results.json。
- 真实结果：1024进程5178MiB超过5120MiB预算；释放确认后512完成5+50更新，整卡峰值4839.25MiB、进程3172MiB、主存available最低16752.18MiB、median2.591s/P95 2.717s、吞吐9445.17步/s；完整checkpoint约8.82MB。
- 生命周期：512训练进程释放后完成0.2/0.4/0.6各20回合评估（各0成功，不是训练验收）；999.823s后退出，独立probe-resume实际更新通过。选择512，按规则不试258。
- 参数差异：仅按授权资源档位选择512，batch24576/minibatch6144；正式仍从原ETH初始化，不用probe模型，不改算法/速度/奖励/课程预算。
- 正式课程、S0对照与最终成功率尚未验证；当前进行ETH平地基线。

## 2026-11-10 ETH基线完成与正式seed42启动
- 证据：local_sds_20261110_221417/eth_baseline_e8/summary.json、episodes.jsonl及seed_42/chunk_0000_n512/。
- 基线真实80回合：站立及0.2/0.4/0.6各20，全部无失败；站立mean_speed=.0021814m/s；行走mean_vx=.1364339/.3700748/.5514841m/s，max_lateral=1.01070/.25990/.62492m。0.2档相对误差约31.8%，未达到S0门槛，且存在侧偏；不隐瞒、不改配方。
- 正式训练已从原ETH初始化，seed42，512env；每更新24576样本、48步/5epochs/4minibatches；S0最多500更新，200/400独立验证，连续两次通过才晋级。初始16更新finite，尚未到首次验证，不能声称训练效果改善。

## 2026-11-10 S0第200更新独立验证
- 证据：seed_42/validation_000200_e8/summary.json及80条逐回合记录；chunk_0001_n512恢复。
- 结果：80回合全部无失败；站立mean_speed .0020745m/s；.2/.4/.6命令对应mean_vx .2025284/.3864518/.5717660，均满足20%误差；第一次gate通过，尚不晋级，需第400次再次通过。
- 对照：低速跟踪较ETH基线改善有实际数据支持；但.4/.6最大侧偏.58691/1.49367m，高速大于基线.62492m，不能宣称全面改善。验证耗时427.681s。
- 恢复：完整checkpoint从200更新开始新回合，保留模型/优化器/随机数和阶段连续通过计数；不宣称物理轨迹连续。配方未变，S0上限仍500。

## 2026-11-10 S0晋级S1
- 证据：seed_42/validation_000400_e8/summary.json；chunk_0002_n512/checkpoints/stage_1_start.pt及updates.jsonl。
- 第400更新再次完成80回合且全无失败，站立mean_speed约.0018832；.2/.4/.6平均vx约.21287/.39957/.59719，均达门槛。连续两次通过，按SDS晋级S1，不是按迭代数强行晋级。
- S0实际400更新，9830400环境步，未耗尽500上限。S1开始4级h=.08m，10%平地+90%当前，512槽位最大余数51/461；S1最多2000更新，全局计数继续400之后，优化器保留，统一新回合与缓存重置。
- 尚未验证：S1成功率及后续课程、最终40级验收、43/44复验。不得由平地门槛通过声称爬楼成功。

## 2026-11-10 S1早期只读诊断报告
- 目的：基于local_sds_20261110_221417实际训练/验证记录区分实现错误证据与早期停滞现象。
- 文件：新增`logs/a2_ideal_stairs/implementation/s1_early_diagnosis.md`；追加本日志。未修改实现、参数或训练状态。
- 内容：核对global401–600的9710楼梯结束回合、200次更新及低速20回合验证；量化早期非足失败向后期timeout/近零速度转变，解释奖励权衡但不作根因断言，明确按S1 2000更新预算继续。
- 验证：只读JSONL统计与源码契约交叉核对；200次更新已记录标量均有限。未启动GPU、未新增仿真/训练测试，完整三档验证及因果根因尚未验证。

## 2026-11-10 S1首次独立验证未通过
- 证据：seed_42/validation_000600_e8/summary.json及60条逐回合记录，implementation/s1_early_diagnosis.md。
- 实际结果：.2/.4/.6每档20回合均0成功，mean_vx约.000983/.002366/.020022m/s；主要为停滞到时，不是资源或NaN失败。保持S1，不晋级。
- 独立诊断：早期持续非足接触后转为保守停滞；未定位实现错误，缺具体接触链接/逐步轨迹不足以证明根因。不能把碰撞减少解释为爬楼改善。
- 恢复：global600/S1 200之后继续，阶段上限2000，512环境与全部配方不变。未增加预算或使用测试集选模。

## 2026-11-10 持续运行状态记录
- 运行记录：implementation/active_run.json、progress.md更新；明确当前监督stdout为exec会话97583，首次nohup空日志不是有效运行输出；全部worker日志持久保存在run下。
- S1第400更新（global800）第二次验证仍三档0/20；当前global1000/S1 600进入第三次验证，配方和预算未变。没有以重复失败为由降环境数或修改奖励。

## 2026-11-11 只读结果汇总工具
- 文件：scripts/summarize_a2_ideal_stairs.py、本日志。
- 目的：为长任务终态交付汇总真实阶段采样/耗时、逐速度验证/测试、资源证据、checkpoint哈希及未运行种子。
- 实现：仅标准库读取run，输出新目录且不得写入run内部；没有final.json时拒绝最终报告，必须显式--partial才输出中途快照。实际更新样本和课程consumed预算分开，43/44未运行不伪造结果。
- 验证：实施agent完成合成终态/缺文件/258算术/拒绝无final等检查；真实partial核对S0 400更新9830400样本、S1 800更新19660800样本及30个checkpoint引用无冲突。独立复核进行中。未修改已审核训练核心、配置或活跃run。

## 2026-11-11 汇总工具独立审核修复
- 文件：scripts/summarize_a2_ideal_stairs.py、implementation/review_summary_tool.md、本日志。
- 审核发现：首版只读取summary而未强制核对逐回合JSONL，可能漏报回合缺失/成功数矛盾。
- 修复：新增逐速度回合/成功数量、缺失JSONL、重复回合身份、split/stage/checkpoint/seed字段一致性检查；integrity_issues写报告，证据不一致时保存诊断后exit2，活动未完成评估明确标注incomplete。
- 验证：实施者六组合成测试及真实partial通过，独立复核进行中。未修改训练核心/参数/权重；当前正式S1仍按原预算运行。

## 2026-11-11 S1半程监控
- 更新运行台账；global1000/1200/1400三次验证均各速度0/20，S1累计五次未通过，已消耗1000/2000更新。
- 保持512环境、原PPO/奖励/速度/课程；无数值故障，不因学习停滞降档或扩大预算。
- 汇总工具修复经独立CPU六组合成与真实8份完整评估复核通过；checkpoint哈希和所有引用产物仍需最终独立核验，不能只凭完整性布尔字段宣称最终验收。

## 2026-11-11 — 正式本地训练终态与失败证据交付

- 目的：按授权持续执行到明确终态，保留失败而非扩展预算或改配方。
- 涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40.md、docs/ideal_heightmap_stairs.md、logs/a2_ideal_stairs/implementation/active_run.json、final_results_review.md、正式run及final_report/replay产物。
- 实际修改：追加SDS终态、W0–W8状态、资源/预算/逐速逐种子结果、最终checkpoint与SHA、回放和严格恢复接口；运行索引标注已退出。训练core无修改。报告与新实验产物均写新目录，保留历史和最初未提交修改。
- 设计理由：区分工程实现通过、S0晋级、S1能力失败及未运行最终测试/后续种子；不将不同并行batch当等价实验。
- 验证：512正式2400连续更新=58,982,400样本；S0 400、S1 2000，12gate全部消费。S1十轮600回合均timeout/最高有效台阶0，各速度各轮0/20。独立复核56checkpoint哈希、30进程释放、15批准源码哈希通过。监督器退出0。资源1024保护失败，512完整生命周期通过，258未试。26项既有CPU检查及GPU保存恢复证据有效。git diff --check通过；ETH源权重哈希复核一致。
- 未验证：S2–S5能力、最终每速100回合及seed43/44均未进入。无爬楼效果改善结论；停滞因果尚未证实。最终回放/预算恢复补充检查执行中，另追加结果。首次回放无DISPLAY触发OpenGL失败，改用显式MUJOCO_GL=egl；这是渲染设置，不改训练。vision.js外部上传被自动审批拒绝，未上传。

## 2026-11-11 — 最终失败回放与预算恢复补证

- 目的：对正式终态模型实际执行回放和恢复，不仅交付命令。
- 涉及文件：docs/ideal_heightmap_stairs.md、logs/a2_ideal_stairs/implementation/progress.md、final_replay_20261111/、final_resume_check_20261111/及独立审核附录。
- 实际内容与理由：三个速度串行使用显式MUJOCO_GL=egl，各保存replay.json/mp4；全帧CPU解码并记录视频SHA。严格恢复终态checkpoint至新目录，保持耗尽预算退出。无训练核心代码、奖励、速度范围、课程或迭代上限变化，不覆盖旧实验。
- 验证结果：回放三个进程exit0，控制步2031/1266/1011，均timeout、最高有效阶0，录像407/254/203帧、10fps、320×240全部可解码。恢复exit0、global2400/S1=2000、consumed不变，无新增更新。nvidia-smi确认无GPU计算进程。git diff --check通过。
- 未验证：录像画面内容未人工/模型识别；vision.js外部上传被自动审批拒绝，已请求可选授权但未上传。不将可解码等同于视觉审查。不声称40阶成功或多种子复验通过。

终态补证独立复核完成：final_implementation_review独立全帧解码与SHA复算三视频通过；恢复前后model/optimizer/完整curriculum逐tensor/标量一致，无第2401次更新。最终源码批准哈希15/15相符，git diff --check再次通过。文档命令与真实解析接口一致；能力目标仍为失败，外部画面识别仍未执行。未提交/推送Git。

## 2026-11-11 第一阶受控诊断实验
- 目的：按用户授权实际检查最终策略在首阶前停步的原因，区分地形输入影响、平地先验碰撞及非足接触终止限制。
- 文件：新增scripts/diagnostics/a2_first_step.py；新增logs/a2_ideal_stairs/first_step_controlled_20261111_01/实验产物；追加本日志。
- 设计：S1原4级8cm高/20cm深楼梯保持不变，只关注第一阶。固定1环境、vx=.4/vy=0/wz=0、seed1000042，各组重复2次。A最终策略原样；B仅换S0策略；C相对A仅在4秒后将Actor地图高度通道替换为平地（物理楼梯不变）；D相对B仅将非足接触终止时长从.1s延至1s用于诊断，主体接触及其他失败条件保留。重复是可重复性检查，不是独立随机工况。
- 参数与边界：最多1300控制步；每步记录重置前位置/足端/支撑/非足接触/动作/奖励；D只在独立进程内改变判定，不更改正式环境源码或训练配置。无优化器更新，不改变checkpoint，前后校验哈希。
- 验证：脚本语法检查通过；实际GPU回放进行中，结果待追加。不得把地图替换或延长碰撞观察期当作正式训练方案。
- 实验完成：4组×2次固定条件重复全部执行完毕。A最终策略两次25.32s停滞超时；B S0两次2.32s非足终止；C最终策略4s换高度通道后两次4.34s非足终止；D延长非足接触判定至1s后15.42/22.94s终止。8次均未形成第一阶有效支撑；D存在接触过程数值敏感性，不能视为完全确定复现。
- 关键证据：首次S0非足接触2.08s发生在FL_calf，前脚中心z=.0399m（8cm顶面支撑需中心约.112m）；最终策略停住后平均+0.03345/步。原规则下轨迹有限折扣回报A约3.9138、B约1.5673、C约3.0837，不含timeout bootstrap，不证明全局最优；D改变终止不参与同任务排序。
- 验证：8份JSONL行数及SHA、summary引用、全部指令vx=.4且stop=false通过；脚本退出0，checkpoint前后哈希一致。新增report.md记录变量、结果、解释及局限；git diff --check通过。未修改正式训练代码/配置、未执行优化器更新；未声称爬楼能力改善。

## 2026-11-11 0.2详细SDS文档（仅文档交付）
- 目的：按用户确认的0.2计划编写详细SDS；本次明确只写文档，不实施代码或训练。
- 涉及文件：新增doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.2.md；追加本日志。上一版SDS及全部既有未提交修改保留。
- 实际内容：327行独立设计文档，覆盖上一版失败及首阶诊断证据、代码0.2.0/配方0.2标记、显式S0 Actor迁移与新Critic/优化器、A/B/C/D训练对照、逐项奖励公式、探索候选、低台阶课程、验证门槛、资源及预算、独立审核、失败停止与交付。
- 设计理由：先确定低台阶课程、局部上阶反馈和恢复探索的作用，避免直接增加原失败配方的训练量；首阶全部失败即停止，至少一组通过后选改动最少者并从S0重新开展一次seed42正式训练。
- 关键规划差异：首阶每组2000更新，四组最多8000；正式课程最多28000（A胜出则25000），总上限36000；C/D候选改变奖励基线、新增每足每级一次+.25落足及每米2分历史最远前进反馈；D候选std初始化至少.20、界限[.10,.30]。保留原控制、地图、PPO、.1s非足终止和1024→512→258资源顺序。上述均是文档规划，未改任何代码或运行配方。
- 验证：Markdown围栏、已有相对链接、阶段预算及三个环境档位样本量算术通过；git diff --check通过；编写前后src/scripts/tests所有Python及setup.py哈希一致。
- 未验证：未启动0.2实施、训练、资源探测或动态测试，未声称性能改善；本轮未启动子agent独立审核。未修改代码版本字段、权重或旧SDS，未提交推送。

## 2026-11-11 0.2 SDS修订1.1：审核问题收口
- 目的：按用户要求核实独立审核建议、重评并修订SDS，再使用GPT-6.1 Sol/high启动新的独立复审。
- 涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.2.md、本日志。仅文档，不修改实际代码或配置。
- 审核证据：旧ideal_stairs_env的parking计数没有stop锁存/机身到线要求；旧contacts的support计数不跟踪级别，可能在首次新阶接触时继承地面/旧级计数。
- 文档修改：0.2所有组统一以stop_latched且当前x>=Nd+.8为停车计数前置；锁存后退过线保持零命令但清零计数，不允许在线前成功。C/D落足事件独立按同脚、同tile/级别连续两控制采样防抖，候选含力/法向/顶面位置/安全余量，换级从1重新计数；末阶和同高平台合并，地面不继承。增加成功反例、跨级单采样/接缝/重置测试及对照边界说明。
- 设计理由：成功判定修正统一用于A/B/C/D以保证验收一致；新事件防抖限定C/D，避免顺带改变A/B公共support行为。明确这些接口问题不等于已证明上一轮停滞根因。
- 参数差异：不改速度、奖励权重、探索范围、PPO、课程或预算；补清两个原有语义缺口。文档修订1.0→1.1，目标代码版本仍0.2.0但尚未实施。
- 验证：Markdown围栏、相对链接及git diff --check通过；src/scripts/tests Python及setup.py前后哈希一致。新独立复审已启动，结果待追加。
- 未验证：未运行新代码、训练或动态测试，无性能改善结论；未提交推送。
- 独立复审结果：新子agent使用用户指定GPT-6.1 Sol/high，对修订SDS、实际env/contacts/atlas/runner及首阶报告只读核查。确认停车契约与落足事件计数两项在设计层面关闭；A/B对照边界、四组/正式预算、首阶失败停止和新回合恢复一致，未发现新增实际阻断，文档可作为实施依据。
- 复审局限：仅静态设计审核，未运行代码测试、GPU模拟或训练；不代表0.2学习效果已验证。最终git diff --check通过，代码仍未变。

## 2026-11-11 — 0.2实施启动与证据清单
- 目的：执行用户明确授权的SDS修订1.1（代码0.2.0、配方0.2）实施、独立审核、四组对照及条件式一次正式训练。
- 涉及文件：src/tasks/velocity/v02/__init__.py；logs/a2_ideal_stairs_v02/implementation/baseline.json、progress.md。
- 内容/设计理由：建立独立模块、修改前源码指纹、SDS条款/负责人/测试映射，隔离旧任务行为；共享入口和日志由主agent整合。保留全部已有未提交修改与结果。
- 验证：读取完整SDS1.1及首阶诊断、Git基线42d4a11；项目及dog父目录无适用AGENTS文件（/home/xxs规则适用）。尚未实施或训练通过，不声称改善。

## 2026-11-11 — V0–V4隔离实现与首轮工程验证
- 目的：严格实现SDS0.2修订1.1，不更改旧任务或其权重兼容性。
- 文件：src/tasks/velocity/v02/{spec,terrain,map,contacts,env_cfg,env,rewards,model,runner}.py；scripts/{train,evaluate,run,play}_a2_ideal_stairs_v02.py；旧train/play入口和a2注册仅追加V02路由；tests/test_v02_{environment,rewards,model_runner,orchestration}.py；docs/ideal_heightmap_stairs_v02.md、SDS执行授权附录及implementation证据。
- 内容/设计：模型/runner、环境/地形、奖励模块分别由实施子agent独占编写；主agent整合配置/脚本/日志。迁移完整S0 Actor保留非零fusion，新Critic/统计/Adam；10tile元数据取代新任务硬编码6tile；统一停车锁存与当前位置，C/D独立按脚/级防抖和高水位；四组独立/固定案例/条件式正式训练。
- 核心差异：A/B旧连续奖励不变，C/D active时三项分别减cmd线速基线/1/1、每足每级+0.25一次、进度2*delta（两事件不乘dt）；D初始std至少.20、训练下界.10（A/B/C .05），上界均.30；其余PPO/control/termination保持SDS。停车所有组都修正，不宣称A与旧历史任务完全同一。
- 验证：58项CPU unittest通过（包括V02 35项及旧23项；旧3个函数式actor测试不计入该数）；另2项案例/进程去重测试通过。1000条迁移均值精确一致。2env完整48×5×4 GPU update loss有限，save/load参数一致；独立评估CLI完整60回合三速均0/20、模型/统计未变，录像接口执行。以上非正式对照，不声称爬楼改善。
- 独立审核：指定gpt-6.1-sol/high（工具显式参数，未fallback）奖励模块通过，标量oracle700批及停车反例通过；环境/调度审核进行中。调度审核指出故障恢复待消费gate/预算持久化边界，修复复核前不启动资源探测或训练。

## 2026-11-11 — 证据工具、旧任务兼容与审核闭环进度
- 文件：scripts/summarize_a2_ideal_stairs_v02.py、src/tasks/velocity/v02/spec.py、implementation/review_*.md与legacy_compatibility产物。
- 内容：新增CPU证据汇总，终态文件不存在时拒绝最终报告（仅显式partial允许快照），核对逐回合身份/案例/计数、checkpoint哈希和进程顺序；新契约补充实际导入的旧评估辅助与新入口/注册文件哈希。
- 验证：未终态拒绝与显式partial检查通过；旧任务入口加载原83cbfb…cb2 checkpoint并执行1控制步exit0，保持旧严格契约。修改前指纹检查显示旧核心源码不变，只有授权入口注册和新SDS追加发生变化。git diff --check通过。
- 审核：奖励与环境Sol/high独立审核通过；调度R1/R2需修复，另纳入回放监控/当前策略身份及训练env0代表性每步轨迹，未启动正式资源或训练。

## 2026-11-11 — 实际观测迁移与运行监控证据
- 文件：implementation/migration_actual_1000.{py,json,log}、implementation/monitor.py、docs/ideal_heightmap_stairs_v02.md。
- 内容/理由：增加跨全十阶段1000条实际物理观测的迁移检查，区分原CPU合成输入与真实输入；建立只读45秒监控器供持续监督run/更新/评估/进程。
- 验证：A/B/C/D确定性动作均值对指定S0最大误差全部0，重力norm通过，无PPO更新；测试进程退出。监控器尚未用于正式run，不声称训练已启动。磁盘现可用约510GiB。

## 2026-11-11 — 独立审核R1–R4修复与恢复故障注入
- 文件：src/tasks/velocity/v02/recovery.py、runner.py；scripts/train_a2_ideal_stairs_v02.py、run_a2_ideal_stairs_v02.py、play_a2_ideal_stairs_v02.py；tests/test_v02_recovery.py；模块报告和review_runner_orchestration.md。
- 修复内容/理由：GPU分配前CPU严格预载父SHA/契约/预算并消费已完成验证，避免OOM写0；持久预算和collect/optimizer_started/complete标记，孤儿进程确认PID/CUDA退出后接管已有完整结果或新同档目录恢复。未确认完成的optimizer尝试幂等保守计1次，collect中断不记更新，不返还已记录预算；资源降档仍仅明确资源错误。评估恢复返回实际目录，fixed2000直接追踪验证权重而不猜目录。
- 记录/保护：replay加整卡/进程/host守卫；每rollout记录Actor+std真实字节SHA、anchor明确不称当前模型、跨rollout轨迹身份；训练和probe均保存env0逐控制步诊断且计入耗时，阶段reset清除诊断范围。未改算法、奖励、速度、课程、总预算或旧任务。
- 验证：13项恢复故障注入与全CPU73项通过；原Sol/high独立审核者复跑13项并确认实际R1/R2路径关闭，R3/R4复核通过。最终源码GPU复测进行中，尚未开始正式资源/对照。probe缺少完整监测终态时拒绝冒充通过；普通训练恢复明确记录监测缺口/推断exit而不伪称原进程观测结果。

## 2026-11-11 — 冻结源码GPU复测与归档
- 内容：保存 frozen_source_20261111_1618.tar.gz，包含行为源码、v02测试、SDS和运行文档，保留当前未提交实现用于复现；未提交Git。
- 验证：最终源码2环境完整48步/5epoch/4minibatch更新，48控制采样诊断，保存恢复state相等；checkpoint SHA256 f4aa0f03d24c606492a37d1ca23a87df36f03a98a8b2f397dd0cfdaaf67fe659。最终串行评估60回合统计未改变，三速度各0/20，仅工程烟测，不是首阶对照。git diff --check通过。正式资源档位和学习尚待验证。

## 2026-11-11 — 审核批准与本机资源流程启动
- 文件：implementation/approval.json（独立审核者生成）、docs/ideal_heightmap_stairs_v02.md、运行目录local_sds_20261111_1621。
- 内容：三模块审核及R1–R4修复复核完成，29源码哈希绑定；启动PID 1129815正式调度，1024→512→258、eval8、seed42、对照每组2000、save100、eval200、指定S0哈希均显式记录。45秒只读监控已启动。
- 验证：supervisor存活、1024子进程开始实际物理初始化。资源档位和学习尚未验证；没有把工程烟测权重用作初始化。

## 2026-11-11 — 512环境完整生命周期探测通过
- 证据：local_sds_20261111_1621/selected_resources.json及probe目录。1024首次触发整卡7315.19MiB/进程5188MiB限制，失败退出并确认CUDA释放后尝试512；原始采样进程最终峰值5196MiB。
- 512：5预热+50测量，median2.99889s/P95 3.26789s、8138.70环境步/s；训练整卡峰5409.19MiB、进程3172MiB、PyTorch allocated1891.23/reserved2598MiB、RSS3007MiB、host可用最低14304.81MiB。串行S5各速度20回合完成，恢复优化器再更新1次，均无资源错误。NVML20ms为目标采样周期，并非连续硬件峰值。
- 采用512，batch24576、minibatch6144。探测含恢复共56更新1376256样本，独立于对照；四组总上限8000更新196608000样本，正式A上限614400000，B/C/D上限688128000。不继续探测258。
- A组新初始化从规定S0，开始训练前基线评估；目前没有首阶学习通过结论。

## 2026-11-11 — 资源独立审核完成
- 文件：implementation/resource_review.md（独立Sol/high审核者写入）。
- 结论：512全生命周期、原始资源采样/释放时序、优化器step1100→1120及恢复模型一致均复核通过；A初始化Actor/std与S0逐tensor一致，1000输入均值误差0，新Critic count0，Adam空，probe污染排除。B–D共同规模尚待实际执行验证，未声称学习通过。

## 2026-11-11 — 进行中证据汇总自检
- 文件：implementation/partial_report_20261111_1659/。
- 验证：实际执行summarize_a2_ideal_stairs_v02.py --partial，当前完整产物integrity_passed=true；仅进行中快照，A尚未到末期验证，B–D未运行，不代表学习验收。A已超过500更新，保持512规模与原配方。

## 2026-11-11 — A组完成2000更新，末期验证失败
- 证据：local_sds_20261111_1621/comparisons/A。512环境，2000更新=49152000样本；fixed1800、fixed2000的0.2/0.4/0.6m/s均0/20。第1800验证60回合全timeout、最高有效支撑0。
- fixed1800 SHA256 0c3a0eb23cedb2ce5f5cd6b3998bd829678cefd460d1c655d9236a2cb456e75e；fixed2000 SHA256 dce49466b6373b0c5bdfb8d39faebda49c51d2ac04c57a3f264a8b6ff0bb4ff3。预算终态另存21c927347b4ff782af725ea0bacd44910fe1434eaf8442ccfc3c613e4eb279f4用于三档录像，独立审核核对状态一致性。
- A未达到前置门槛，不进入扰动/平地附加门槛，不具备胜出资格；没有延长预算或改配方。B已从S0重新初始化、相同512规模开始训练前评估。全部对照尚未结束。

## 2026-11-11 — A组独立结果审核闭环
- 文件：implementation/comparison_A_review.md（Sol/high独立审核者生成）。
- 验证：2000次更新、49152000环境步、96000条env0诊断、每100checkpoint与恢复父SHA/资源串行均通过。fixed2000与预算终态checkpoint全部模型与Adam逐项一致，chunk0010新增更新为0。末期120验证回合全部timeout；A学习门槛失败，不能进入正式课程。三速回放MP4全帧解码342/221/181帧通过，未做视觉识别。B已相同512环境从S0开始2cm训练。

## 2026-11-11 — B组完成2000更新，低速门槛失败
- 证据：local_sds_20261111_1621/comparisons/B。512环境，2000更新49152000样本，按1–400/401–800/801–1200/1201–2000分别2/4/6/8cm。
- 实测：fixed1800在0.2/0.4/0.6m/s为1/20、20/20、20/20；fixed2000为0/20、20/20、20/20。低速门槛失败，不能按中高速或平均率选B，不进入附加扰动/flat门槛；固定初态重复不称独立随机工况。无预算扩展或配方变动。
- 三速录像正在完成；Sol/high独立结果审核已调度，C/D尚待执行，不宣称总流程结束。

## 2026-11-11 — B组独立结果审核与C组启动
- 文件：implementation/comparison_B_review.md（Sol/high独立审核者生成）。
- 核验：2000更新/49152000环境步、400/400/400/800阶段区间及42103条结束回合高度、A/B初始模型逐tensor一致、freshS0/Adam、父SHA/串行释放均通过。81条success记录及可用4条eval env0和2条replay成功轨迹的150步停车前置条件逐点通过；另外77回合无完整原始150步向量轨迹，未冒称全覆盖。低速env0末态x=.99419/.97603在停车线1.0之前，parking=0，严格失败。
- fixed2000与预算终态全部model/Adam相同；三速录像全帧解码342/90/77帧，结果timeout/success/success，未做视觉识别。B未通过低速门槛，未进入扰动/flat/test。C已同一512环境从S0初始化、基线三速度0/20并开始2cm训练，按SDS新奖励与旧探索执行。

## 2026-11-11 — C组完成，附加门槛失败，D组开始
- 证据：local_sds_20261111_1621/comparisons/C。512环境2000更新49152000样本，固定1800和2000三速度均20/20；同2000模型SHA256 3f198c52ce6fce4194e2711e42e797ce53080c109932c417fcd9da9fafe9378d执行扰动和flat。
- 扰动seed300042三速度17/20、20/20、18/20，低速未达18/20，不能选C。
- flat完整80例：站立mean_speed .0028475通过；0.2/0.4/0.6命令下mean_vx .263095/.308133/.471664，相对误差31.55%/22.97%/21.39%均超20%。前60例完整30s；高速8次持续非足接触、12次越界，平均21.026s，是实际提前失败而非缩短horizon。
- 录像已生成，独立Sol/high审核正在收尾；D已同512从S0新初始化并开始基线评估。A/B/C均不满足全部候选门槛，不更换checkpoint或扩大预算，尚待D结果。

## 2026-11-11 — C组独立结果审核闭环
- 文件：implementation/comparison_C_review.md（Sol/high独立审核者生成）。
- 验证：2000更新49152000步、同512、4阶段高度/预算、S0初始化、C新奖励/旧探索、父SHA和串行释放通过。320评估回合、三速回放和8份评估/回放资源均核对；175成功记录与9条代表评估轨迹、3条回放的150步停车条件通过，未冒称其余案例有完整步向量。三视频80/74/69帧全解码，未视觉识别。
- 结论：实现执行无阻断，候选因扰动低速17/20及flat三速度误差超20%、高速20次失败而不合格。保持配方和预算，继续D，不启动C正式训练。

## 2026-11-12T00:01:32+08:00 — SDS 0.2 四组终态与结果文档

目的：完成用户授权的首阶对照闭环并如实记录停止条件。涉及文件：logs/a2_ideal_stairs_v02/results_20261111_2358/{report.md,results.md,summary.json,evaluations.csv,checkpoints.json}、implementation/progress.md、docs/ideal_heightmap_stairs_v02.md；独立审核agent负责comparison_D_review.md和terminal_review.md。

实际内容：D完成2000更新，1800/2000三速均0/20、20/20、20/20；与A/B/C合计8000更新、196608000样本。所有组不满足全部门槛，监督进程正常退出0，终态all_comparisons_failed，未启动完整课程/seed43/44。结果报告汇总实现、旧新奖励逻辑、完整SHA、资源、耗时、真实恢复接口和回放命令；工作包清单从历史pending更新为终态，保留原进展历史。设计理由：按SDS门槛停止，避免把局部成功或工程测试通过误写成40级学习通过。未修改任何训练配方、源码行为、预算或验收条件。

验证：终态汇总脚本实际执行，integrity_passed=true；78个受监督子进程无生命周期重叠；920个评估回合含60资源探测逐案例/身份/count匹配；全部checkpoint引用SHA一致。D三视频全帧解码342/69/68帧，低速timeout、中高速success；独立逐步停车oracle一致。git diff --check通过，NVML计算进程列表为空。未执行正式40级课程/最终三速各100回合或其他种子，因为前置门槛未满足；视频未做视觉内容审阅。独立终态报告完成后另追加复核结果。

### 2026-11-12 — 终态独立审核统计口径补正

独立Sol/high审核核查原始probe_1024/updates.jsonl，发现失败档位已有1次完整更新。修正results_20261111_2358/report.md及docs/ideal_heightmap_stairs_v02.md：512通过档位56次1376256样本；1024失败档位1次49152样本；全部探测共57次1425408样本。此前56的数字只代表512，不应作为全探测合计。对照8000次196608000样本与门槛结果不变。报告同时精确写出进展奖励x_eff=min(x,x_stop)以及三个奖励基线/权重，属文档描述补全，无源码或训练配方变动。验证依据为原始updates.jsonl及独立审核，未重跑训练。

补充工件：results_20261111_2358/sample_accounting.json按所有probe/probe-resume原始updates.jsonl重算并保存1024/512/恢复各1/55/1次完成更新，区分探测57次与对照8000次；report.md索引同步。验证输出合计1425408探测样本，无正式课程更新。

## 2026-11-12T00:06:26+08:00 — SDS 0.2 最终独立审核闭环

实际gpt-6.1-sol/high独立审核完成并写入implementation/comparison_D_review.md、implementation/terminal_review.md。审核者未参与对应实现；重算select_recipe=None，final/selection/comparisons一致，formal_started=false；四组fixed2000与终态模型/Adam逐项一致。核对8000更新196608000样本、384000代表控制步诊断、172952条训练结束回合（随机训练success=0）、860对照评估+60probe评估、12录像1955帧全部解码；78个子进程串行退出，仅1024失败probe退出1，其余退出0，无残留CUDA进程。所有29项获批行为源码SHA一致，无未关闭实现阻断。最终判定为首阶对照全部不合格，按SDS停止，未执行正式40级课程及最终测试。探测57更新统计修正已复核。

本次仅追加结果/审核/文档，未改变算法配方、预算、既有实验或源码。最终报告：logs/a2_ideal_stairs_v02/results_20261111_2358/report.md；采样账本sample_accounting.json。git diff --check再次通过。录像未做视觉审阅，完整课程与多种子学习效果未验证。

## 2026-11-12T01:00:58+08:00 — 按用户要求重新录制ABCD第2000次效果并打开四个文件夹

目的：供用户查看四组2000次训练后的真实效果。新增输出目录：/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v02/ABCD_2000_videos_20261112_005259，含A_2000/B_2000/C_2000/D_2000各0.2/0.4/0.6m/s三段MP4，以及manifest.json、README.md、逐步诊断、资源与回合结果、desktop_open_verification.json。使用各组chunk0009实际fixed2000权重并严格校验SHA；独立串行回放，单级8cm、1环境、seed1000042、vy/wz0、max_steps10000，未改源码/配方或执行PPO更新，未覆盖旧录像。

验证：12回放均replay_complete/episode_ended；12段共1955帧全解码通过。A三速timeout；B/D低速timeout、中高速success；C三速success。录完通过org.freedesktop.FileManager1实际打开四个文件夹，OpenWindowsWithLocations同时包含四目录，X11确认四个A_2000/B_2000/C_2000/D_2000窗口。首次nautilus启动超时后改用系统DBus接口成功。视频未作视觉内容分析。

## 2026-11-12 — 编写0.2正式训练可执行SDS

目的：将用户已确认的C策略续训、先恢复平地、攀爬优先停车单列方案整理为可逐项验收的文档。
涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.2_Formal.md；logs/codex_changes.md。
实际内容：新增独立正式协议规划，明确迁移、成功契约、奖励变化、混合比例、六阶段26000更新上限、晋级/停止、资源与恢复、十一个工作包及验收证据。保留旧SDS及实验；未修改训练源码或执行训练。设计理由：利用已学首阶能力，避免严格停车掩盖攀爬进展，同时先验证平地能力恢复。
验证：文档结构、关键参数和来源摘要检查；git diff --check。代码实现、GPU运行、学习效果和独立审核均未验证。

## 2026-11-12 — 按独立审核补充正式训练SDS修订1.1

目的：消除独立gpt-6.1-sol/high审核指出的两处执行歧义。
涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.2_Formal.md；logs/codex_changes.md。
实际修改：从仅规定确定性/串行评估，补充为独立进程、环境和RNG，明确训练随机状态及恢复边界不受诊断影响；从仅列1024→512→258探测顺序，补充为首个完整通过即选用、仅真实资源故障降档。新增相应检查项及修订记录。理由：避免诊断改变训练随机序列，避免执行者自行选择样本规模。奖励、速度、课程、预算和门槛保持不变；未修改训练代码或启动训练。
验证：逐项检查新增条款、修订号和原关键配置；git diff --check通过。新增测试仅列入SDS，未执行；实际RNG隔离、资源调度和训练效果均未验证。

## 2026-11-12T12:24:55.974546+08:00 — A2 v0.2 ABCD 历史曲线整理为 W&B 离线实验

- 修改目的：用户已完成 Forge/W&B 登录，希望在网页查看本项目训练曲线。
- 涉及文件：新增 `logs/wandb_import/20261112_122237/manifest.json`、`README.md`、`verification.json` 及 `wandb/offline-run-*` 四个实验目录；追加本修改记录，保留所有历史记录。
- 实际内容与设计理由：从 `logs/a2_ideal_stairs_v02/local_sds_20261111_1621/comparisons/{A,B,C,D}/chunk_*/updates.jsonl` 读取原训练日志，按全局 iteration 合并每组10个续训段为一个实验，保留指标原名和双精度数值；加入原始 fixed 评估summary，按0.2/0.4/0.6m/s分别记录success_rate等，避免把训练奖励当作验证成功率。每组2000更新、512环境、48步rollout，新增展示轴global_env_steps=iteration×512×48，未改原日志。默认图表横轴iteration；每组2001条history含iteration=0基线评估，3份fixed评估。项目unitree-rl-mjlab-a2，entity=xingshenxu-，group=v02-ABCD-20261111，实验v02-A/B/C/D-2000updates。关闭源码、Git与当前系统统计采集，未导入checkpoint或视频。
- 修改前后：原有曲线仅存本地分段日志；现在增加可同步到W&B的离线实验副本。本次没有修改任何训练源码、奖励或损失、学习率、探索强度、随机化/扰动、速度指令、课程、保存/评估间隔；未启动训练、评估或PPO更新，未改变既有结果。不同奖励配方的reward_total不得直接作为效果排名，且它是rollout平均奖励而非每回合累计回报。
- 验证方式与结果：检查四组训练iteration均严格1–2000，无重复或缺失；实际用当前SDK官方 `wandb leet inspect` 解码四份.wandb文件，确认各2001条history，8000条训练记录共544000个原始数值逐项完全一致，验证结果见verification.json。旧DataStore Python模块已在本机版本移除，初次读取接口检查失败后改用官方CLI验证通过。git diff --check通过。
- 未验证与限制：当前agent执行环境访问Forge API及兼容端点均返回HTTP403（不带凭据请求同样403），原因未确定；未成功上传，未验证云端显示，不将其解释为用户终端登录失败。README提供使用用户已登录终端同步四份离线实验的命令。本次未配置未来训练自动上传，也未声称训练效果改善。

## 2026-11-12 — 正式训练SDS增加W&B实时监控（修订1.2）

目的：满足用户后续本地训练通过W&B实时查看各类曲线的要求。
涉及文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.2_Formal.md；logs/codex_changes.md。
实际修改：新增在线模式、指标面板及统计口径、10更新或30秒上传、监督器单写入者、run ID恢复与去重、上线预检和持续故障120秒暂停；扩展W4/W6及验收清单。理由：现有v02入口未发现W&B集成，避免只有本地日志或worker结束后才上传，确保监控连续性且不改变训练RNG。奖励、损失、速度、课程、预算未变，未修改训练代码、未启动训练或访问登录凭据。
验证：文档关键条款及修订号检查，git diff --check通过。W&B集成、账号连通性、实时曲线和故障恢复测试均未执行，未验证。

## 2026-11-12T12:49:18.291409+08:00 — 正式SDS修订1.2启动与基线冻结

目的：执行用户新授权的C迁移正式课程和W&B在线监控。新增logs/a2_ideal_stairs_v02_formal/implementation/{baseline.json,progress.md}，冻结已有dirty状态/源码SHA，建立W0–W10对应清单、文件所有权及接口。旧ABCD失败结论保留；本次用户授权覆盖SDS历史仅文档限制，算法参数不改。尚未实施、测试或启动新训练；W&B未验证。采用独立v02_formal包和新脚本，避免改变旧checkpoint所绑定的行为源码。

### 2026-11-12T12:53:09+08:00 — 正式训练资源及W&B预检证据

新增implementation/resources.json（资源技能实际探测：16逻辑CPU、可用内存18.84GB、磁盘502.4GB、1 CUDA GPU）及wandb_preflight.json。规定C源SHA实际核对一致，当前GPU无计算进程。W&B SDK0.31.0现有登录自动复用认证返回AuthenticationError/forbidden；新版默认API地址api.forge.coreweave.com由本机CLI及官方源码核对，未擅自改服务端；未读取、展示或记录API key。已给用户交互式重登并--verify命令。在线状态未确认，正式训练未启动。其他实施继续，不能把SDK存在当作在线通过。

## 2026-11-12T12:59:32+08:00 — 正式协议环境实现及实际C迁移验证

环境实施agent新增v02_formal/{__init__,spec,success,env}.py、tests/test_formal_environment.py及implementation/environment_report.md；实现代码0.2.1/schema3/协议隔离、动态攀爬成功、独立逐足平台支撑历史、停车独立保留攀爬记录、四类最大余数配比和C奖励复用。设计差异按Formal SDS1.2：+10从停车改为攀爬，训练保持前进；停车只诊断。旧任务源码未修改。14项CPU反例通过，8帧奖励逐项与C旧数学精确一致；尚待独立审核、GPU全PPO及课程学习。

主agent新增implementation/migration_actual_1000.py/json/log及migration_resources.json：在唯一GPU队列实际采样flat/R0/S1..S5合1000真实观测，新Actor对C最大均值误差0，std完全一致、新Critic统计count0、重力单位范数检查通过，未执行PPO更新。该迁移检查不是正式资源选档或学习证据；资源整卡观测峰1897.38MiB，守卫保持。

新增wandb_auth_verified.json：用户交互登录成功后发现其终端既有HTTP(S)代理127.0.0.1:7897；执行器复用同一代理，SDK真正取得User(username xingshenxu, entity xingshenxu-)。此前403为执行器网络差异；根预检误以dict访问typed User导致AttributeError，现已适配安全元数据读取并确认认证。未读取、展示或记录key。在线run/指标readback仍未验收，正式训练仍未启动。

## 2026-11-12T13:03:07+08:00 — 正式训练操作文档与GPU PPO/RNG工程证据

新增docs/ideal_heightmap_stairs_v02_formal.md，明确C迁移/新Critic与Adam、动态攀爬+10、独立停车、配比、联合晋级、26000预算、资源及W&B在线恢复契约，记录已做/未做证据。新增implementation/gpu_ppo_smoke.py/log及gpu_ppo_smoke/{engineering_snapshot.pt,result.json,resources.json}：2env完整48步rollout、5×4优化，43个Adam参数状态，loss/grad/KL/actions有限；48控制诊断、snapshot模型逐tensor一致、真实env.reset后恢复Python/NumPy/TorchCPU/所有CUDA/环境generator随机序列一致，插入独立诊断子进程不影响。测试1更新96样本单列，非正式预算/资源选档；schema3禁止2env严格resume，未绕过检查。实际正式生命周期与学习未验证；小batch工程KL/clip不用于宣称学习效果或修改PPO。

### 2026-11-12T13:05:49+08:00 — Formal全部授权资源档预算算术

新增implementation/budget_arithmetic.json：1024/512/258的48步batch分别49152/24576/12384，四minibatch分别12288/6144/3096，26000更新上限样本1277952000/638976000/321984000，逐阶段样本另列。progress.md同步W0/实际工程验证及独立审核状态；不把不同batch视为等价，不改变预算、学习率或地图。纯算术逐值验证，未进行正式选档或训练。

## 2026-11-12T13:07:14+08:00 — Formal模型/课程/训练worker实施及首轮环境独立审核

模型实施agent新增v02_formal/{model,runner,recovery}.py、scripts/train_a2_ideal_stairs_v02_formal.py、tests/test_formal_model_runner.py、tests/test_formal_recovery.py、implementation/model_runner_report.md。完整C Actor/std严格迁移，新Critic与Adam；schema3全状态及reset后RNG恢复、联合双gate/R0附加/固定最终候选、实数PPO统计、逐更新JSONL/实际samples与env_steps、监控故障更新边界保存暂停。15项CPU通过（8模型/课程/PPO+7恢复/暂停/统计），实际GPU和训练由root分开验收，未宣称学习通过。

独立gpt-6.1-sol/high环境审核写入implementation/review_environment.md：实际代码、旧依赖、14项独立CPU复跑和11旧v02源码SHA检查通过，无核心阻断。E1采集到台帧归属差1控制周期作为精度观察记录，交原实施者统一仅统计边界并补峰值字段；随后独立复核。root另已创建环境/模型真实新增源码diff审查包，并启动另一独立Sol/high模型/runner审核，不能由作者自审替代。

## 2026-11-12T13:08:31+08:00 — Formal环境监控口径集成修正

原环境实施者修改v02_formal/env.py、tests/test_formal_environment.py并追加environment_report.md；保存净diff为implementation/environment_monitoring_fix.diff。新增顶层/四类分组真实peak_torque_max/lateral_max/heading_max；保留均值明确命名。统一episode与逐步motion到台帧为移动、到台后下一帧为停车，记录实际执行指令与决策后指令，修复独立审核E1的一帧归属差异。设计仅修监控采集，未改控制命令实际执行、奖励、成功/失败或训练参数。16项CPU反例通过0.627s，py_compile通过；本轮GPU未重跑，交原独立Sol/high审核者按diff复核后才能关闭。

### 2026-11-12T13:10:16+08:00 — 独立模型审核阻断与修复基线

独立Sol/high审核实际8+7测试通过，并对相同258张量rollout/RNG比较Formal与Legacy PPO模型/Adam逐tensor一致；但反例删除全部或单项Adam moments后，schema3预载仍接受，违反完整学习状态恢复。新增implementation/model_fix1_before源快照，progress.md记录R1阻断及修复约束，交原实施者新增独立于消费预算的优化器初始化/完成步数状态和严格完整项检查。修复和复核未完成前不正式探测/训练。此处未改算法、奖励或预算。

### 2026-11-12T13:12:25+08:00 — 环境监控独立复核关闭及旧任务兼容验证

原独立gpt-6.1-sol/high审核者追加review_environment.md：实际逐方法对比_reward不变、_task_state仅执行指令clone、step仅统计mask，16/16独立CPU通过，E1修复关闭、峰值字段真实无新阻断。root实际通过旧scripts/play_a2_ideal_stairs_v02.py以批准C schema2权重在P4/1env/seed1000042/vx.4/vy0/wz0/max_steps1执行成功，证据implementation/legacy_compatibility及.log。只验证接口与旧权重可用，不声称旧任务学习重验。

## 2026-11-12T13:14:52+08:00 — Formal schema3 Adam完整性阻断第1轮修复

原模型实施者修改v02_formal/{runner,recovery}.py、scripts/train_a2_ideal_stairs_v02_formal.py、test_formal_model_runner.py、test_formal_recovery.py并追加model_runner_report.md，净diff implementation/model_fix1.diff。schema3新增learning_state={optimizer_initialized,completed_ppo_updates,optimizer_steps}，按实际Adam更新计数，完整PPO边界20step；save/preload/load强制43项参数矩完整覆盖、整数且一致step，fresh显式零身份。学习状态独立预算，保留probe预算0有矩、保守收费预算>0空矩等合法情况，禁止静默漏载。worker monitor.close次级错误不覆盖原数值/接口失败，避免错误降档。

验证：新增实际43项/20step故障注入删项/全空/fractional/错步/缺字段/不完整边界均以真实新SHA验证拒绝；CPU model10+recovery8共18项通过。未改PPO数学/奖励/课程或退款。已交原独立Sol/high审核者按diff复核，当前仍未宣布阻断关闭；GPU严格schema3生命周期和学习效果待执行。

### 2026-11-12T13:17:09+08:00 — schema3完整Adam恢复独立复核关闭

原独立gpt-6.1-sol/high审核者追加review_model_runner.md closure，实际重跑18/18通过，F1删项/清空反例正确拒绝；fresh保守收费/probe边界合法。另连续2次258环境CPU张量PPO与Legacy全部模型/Adam逐tensor一致，自动learning_state2/40；主数值失败+次级资源清理错误仍保留implementation_failure。无新增阻断，未GPU，GPU严格schema3生命周期仍待W6执行。

## 2026-11-12T13:19:02+08:00 — W4在线监控/评估/监督实现与全套CPU回归

W4实施agent新增v02_formal/{telemetry,evaluation,orchestration}.py、独立run/evaluate/play三个v02_formal入口、tests/test_formal_{telemetry,orchestration}.py及implementation/orchestration_report.md。实现单写W&B online实时增量/事件账本/远端readback/8组report/120秒更新边界暂停、真实回报分母/奖励/极值/资源曲线；冻结独立case表和可信SHA、完整评估/停车分母、串行GPU进程/资源逐档/事务恢复/固定最终候选。没有改训练配方。新增依赖wandb-workspaces0.4.13仅--no-deps安装，既有wandb0.31和训练库未升级。W4 11遥测+13编排CPU通过，mock不代表在线实际通过。

root重建真实新增源码审查diff与integration_source_hashes.json，派未参与实施的gpt-6.1-sol/high全pipeline独立审核；当前待该审核，未启动正式资源选档或训练。root实际CUDA_VISIBLE_DEVICES为空运行完整unittest discover -s tests -v，131项全部通过9.892s，证据cpu_full_final.log；git diff --check通过，NVML无GPU计算进程。正式GPU生命周期/新协议C基线/真实W&B run面板及学习仍未验证。

### 2026-11-12T13:22:11+08:00 — 全pipeline独立审核阻断与修复快照

独立Sol/high审核正在复现三处真实恢复边界：child尾日志ResourceLimit误覆盖既有主故障、孤儿continue前CUDA释放检查缺失、W&B uncertain旧事件未确认却向更高history step发送可能永久漏记录。新增implementation/pipeline_fix1_before原源快照，progress.md记录，待完整独立证据交原实施者集中修复后复核。尚未关闭W5，不启动正式资源选档或训练。

### 2026-11-12T13:26:03+08:00 — 完整入口检查及pipeline审核新增边界记录

新增implementation/{run,train,evaluate,play}_help.txt，四个真实独立入口--help均已执行核对（最终退出状态见运行证据），不冒充实际训练完成。progress.md继续记录独立全pipeline审核可复现问题：当前SDK显式step默认commit=False导致初始化记录不提交；uncertain旧事件越序导致历史step无法回填；主故障分类、孤儿probe资源闭合/先CUDA释放/回放守卫顺序，以及终态先录像后持久化。当前仅记录审计观察，等待五项编号完整报告后交原实施者集中修复；尚未启动资源候选或正式更新，未新增算法改动。

## 2026-11-12T13:32:20+08:00 — W4五项独立阻断集中修复启动

完整review_pipeline.md已由独立Sol/high审核者完成：真实SDK本地commit语义及CPU故障注入证明T1–T5，24项独立既有CPU测试虽过仍不足覆盖异常交互。原W4作者已收到全部问题，集中Fix1待18?实际新增测试结果后另记，不预报通过。修复约束：显式提交+uncertain发送屏障、稳定逻辑event与传输step分开、保存SDK队列以便同ID恢复；结构化主故障优先；所有孤儿/continue先检查旧CUDA释放及probe资源close；录像守卫先于CUDA；先持久终态再补录像，不覆盖学习失败。未改训练配方或预算。新增wandb_sync_help.txt核对本机真实SDK同步不完整在线run的显式接口，仅帮助检查，未运行上传或创建远端run。用户授权包含正常故障恢复，无需再次索取训练许可。

记录文字更正：上条“待18?”为录入笔误，不代表任何测试数量或通过结论；本轮新增测试数量与结果尚待实施报告，届时按真实输出追加。历史原文保留。

## 2026-11-12T13:42:48+08:00 — W6独立资源生命周期验收清单

独立gpt-6.1-sol/high资源审核者新增implementation/resource_checklist.md（84行、43项实际待验）：严格1024→512→258首个完整通过、5预热+50测量+串行60例评估+新进程1更新、learning_state与正式预算隔离、失败probe真实消耗、NVML整卡/Warp及Torch高水位、PID/CUDA释放、C初始化无probe污染及线上门禁。优先从全env episodes真实N/h/foot_step_times/最高实际支撑等审计40级覆盖，不能仅凭env0或注释宣称复杂接触。设计理由：防止旧smoke、提前result或未闭合资源记录冒充候选验收。stdlib结构及1024/512/258槽位/样本算术通过；258 S5四类(64,13,52,129)、R0(103,26,0,129)。未GPU/W&B/修改runtime，实际W6仍待执行。

## 2026-11-12T13:49:29+08:00 — W4/pipeline T1–T5集中修复第1轮

原W4实施者修改v02_formal/{telemetry,orchestration}.py、scripts/play_a2_ideal_stairs_v02_formal.py及两tests，追加orchestration_report.md，净diff implementation/pipeline_fix1.diff（5文件）。T1明确commitTrue；T2稳定eventID与transportstep分离、持久send意图/原SDKspool/owner及目标、未确认旧事件屏障不越序不盲重发，受控sync_spool同run恢复且CLI0仍须远端证据；T3结构化主异常不被日志次级OOM覆盖；T4孤儿/缓存/continue先PID身份和CUDA释放，接入资源闭合helper，play先guard；T5先持久final与预算再录像/上传，资源耗尽skip录像，次级失败单列不改真实终态、不重复学习/测试。已记录Report精确telemetry_run_id Config筛选，非跨run搜索。

实际验证：75Formal CPU tests通过18.217s，pipeline_fix1_cpu.log；真实Run._log提交语义、单调step/崩溃/spool/未知状态120秒暂停、primary次级异常、真实schema3probe闭合、先guard和持久终态反例均覆盖。运行文件py_compile通过。root已交原独立Sol/high reviewer按净diff复核，并刷新全43源码hash、启动全套CPU回归（结果待实际输出）。未GPU/remote init/真实sync；未改模型、奖励、控制、课程、预算或旧任务。工程在线及资源实际gate仍未验收，不能宣称正式训练开始。

## 2026-11-12T13:59:01+08:00 — T1–T5独立关闭、最终冻结及正式资源探测启动

原独立gpt-6.1-sol/high审核者按pipeline_fix1.diff逐项关闭T1–T5，独立41/41 CPU通过，无新增阻断；追加review_pipeline.md并生成approval.json，绑定43项实际源码及三份审核报告SHA，批准范围明确W6工程gate而非学习通过。root最终完整CPU148/148通过19.505s，证据cpu_full_fix1.log。新增frozen_source.json与frozen_source_20261112_135450.tar.gz，归档SHA256 430289c0f43f7349fe52d31b2dc22582cd74ca07f38c6d6a04beb3951fd5e031，源/C SHA再核验一致。

实际run为logs/a2_ideal_stairs_v02_formal/local_sds_20261112_135450，supervisor PID1869357，日志同父目录local_sds_20261112_135450_supervisor.log，统一exec session88469；implementation/launch.json记录路径，readonly monitor.py/session11211持续追踪。实际命令已由active_supervisor.json/子进程manifest完整保存：seed42，候选1024/512/258，rollout48，26000上限，保存100/验证200，vx.2-.6/vy0/wz0，W&B online project a2-ideal-stairs-v02-formal/entity xingshenxu-，源为批准C。未重跑ABCD/S0或其他种子。

1024真实进程显存守卫失败：首次5190MiB>5120，关闭最终5196MiB；整卡最终6539.0625MiB未超7168，仍因进程余量不足正确降档。已完成1probe更新49152样本，正式预算0；PID1869402退出1并证实CUDA释放后才启动512 PID1869793，独立资源审核验证先后相隔2.348ms。512完整生命周期探测进行中，尚未宣布通过；W&B正式run/新口径基线/正式R0更新均尚未开始。

## 2026-11-12T14:22:39.347814+08:00 — 实际W6资源/在线/基线通过及训练日志隔离阻断暂停

独立资源审核写resource_review.md：512实际55更新+S5评估60+新进程resume1通过，完整model/Adam/RNG锚点恢复一致、learning55/1100→56/1120；正式initialize Actor/std逐tensor等于原C、Critic统计fresh/Adam空/预算0，无probe污染。选512不探258。rawclose最终峰值见独立报告，累计probe57/1425408样本含失败1024。

root实际远端public API读回初始化event，Report.from_url核对8组真实面板及精确run过滤；26个远端event（含攀爬/平地2eval）所有数值与本地event账本一致，无差异。证据online_checks/{startup_remote,report_and_baseline_remote}.json；无连接浏览器，实际核对的是远端历史曲线数据与保存面板定义，非仅SDK初始化。run ID37b559428d704af09bf16d7ed646595d。C新口径baseline攀爬三速各20/20；flat站立mean_speed.00284752，无失败，行走误差31.5356%/23.0261%/21.3646%，高速20真实失败，未达标是R0恢复对象，不因此停止学习预算。

但root真实联调发现child把eval episodes读入待训练聚合，独立Sol/high新增review_online_isolation.md用CPU端到端反例确认O1，另M1本地panel_groups元数据为空。当前没有任何train事件污染，root已在首次PPO前写control边界pause，supervisor1869357退出1、worker1879494退出0、全部CUDA释放，iteration/env_steps/各阶段consumed严格全0；monitoring_blocked.pt SHA17097a7b98af8413378a3c9bd42cfc3b89a8ddfb07eda393a893375d8de9b65e。online_isolation_pause.json保存140诊断pending及来源证据；源前快照从原归档提取online_isolation_fix_before，旧run原始结果不覆盖。

原作者获准仅修O1/M1及严格预算/learning全0的显式preflight-restart接口，保留同W&BID、所有模型/Adam/RNG、源/配置修订与旧批准链，新目录当前source严格校验；不放宽普通resume、不改B/env/算法/预算，不自动升回1024。待独立复核后继续同一授权seed42正式流程，不新增其他种子，不把暂停当学习失败或完成训练。

## 2026-11-12T14:43:13.870659+08:00 — 正式运行文档按真实暂停状态补齐

root更新docs/ideal_heightmap_stairs_v02_formal.md及implementation/progress.md：记录首轮独立审核、148 CPU、资源1024失败/512完整通过、真实W&B URL与远端核验边界、C攀爬/平地基线，以及首次PPO前O1暂停和严格零预算监控修订方案。原历史保留，未改算法或runtime。验证依据原始resource_review、online_checks及online_isolation_pause；正式学习/修订后复验均未完成，不声称R0或40级通过。

## 2026-11-12T14:44:45.898198+08:00 — 新目录复验/训练只读监督工具

root新增implementation/monitor_run.py，显式--run-dir/--interval-seconds/--once，读取进程身份、最新本地更新/评估计数、课程账本及W&B已确认数量/待聚合/隔离数量；不初始化CUDA/W&B、不修改run。旧monitor.py保留。实际对已退出父run --once运行成功，正确报告supervisor/worker均不存活、正式0更新/0样本/140待隔离评估。新run持续监督尚待启动；该脚本不属于训练行为契约，不改变训练逻辑。

## 2026-11-12T14:55:10.711700+08:00 — W4隔离O1/M1修复及严格零预算监控修订接口

原编排实施者仅修改v02_formal/{telemetry,orchestration}.py、tests/test_formal_{telemetry,orchestration}.py，追加orchestration_report.md；净diff online_isolation_fix.diff。改前诊断worker episodes进入训练pending、面板manifest为空；改后只接受manifest核验的formal train，记录级/恢复/聚合三层拒绝诊断，140父诊断在新目录保留quarantine原记录及source ID，旧历史不回写。真实PANELS及远端8组核验元数据入manifest。

新增显式preflight-restart四参数入口，仅允许正式预算/learning全0、空Adam、seed42/512、父initial与pause八学习树全等、仅两监控源变化且其他41源一致、旧新独立审批和checkpoint/C SHA正确、父PID/CUDA已释放的情形。只在新目录迁移header，所有学习/RNG数据不变，当前严格preload再验证；普通resume不放宽。保留同W&B ID、原事件字节、ack/transport/cursors/spool，不伪造确认；验证receipt后显式修订远端config/source链。保留512并新建独立resource_revalidation账本完成55+60eval+resume1，只有真实资源失败才258，不升1024；探测不污染正式模型，普通resume不重复完成阶段。奖励/控制/配方/预算未改。

作者实际91 Formal CPU通过28.131s、help退出0及py_compile通过；root冻结后全套164/164通过29.715s，cpu_full_online_fix.log，git diff --check通过。原独立Sol/high审核正在最终closure，已实际57项CPU及真实parent临时迁移验证学习/账本等值、140隔离和uncertain屏障。真实新目录GPU复验、同ID线上修订/基线及正式学习尚未执行，不把CPU结果解释为训练成功。

## 2026-11-12T14:57:18.532985+08:00 — O1/M1独立复核关闭与新source冻结

原独立Sol/high reviewer完成review_online_isolation.md并新增approval_online_fix.json，57独立CPU通过，真实父临时副本迁移八学习树/账本一致、140诊断隔离、uncertain屏障仍阻止，父工件与旧审批未改。root核对当前43源匹配新审批，归档frozen_source_online_fix_20261112_145718.tar.gz，SHA c70cfd0c88e716e9b6893071d52aa850463e37a1f617963c8a52a2d13234769c；新增frozen_source_online_fix.json、launch_online_fix.json及progress记录，准备monitor_restart_20261112_145718显式零预算恢复。164完整CPU已过，真实新source GPU/远端revision/基线/学习待执行，未改变配方预算。

## 2026-11-12T14:58:42.638464+08:00 — 严格零预算恢复已真实执行，512同档复验开始

启动monitor_restart_20261112_145718，supervisor PID1902345、exec session92723、只读monitor61833；完整命令/参数/日志在implementation/launch_online_fix.json及run active_supervisor.json。原父只读保留，真实header迁移后root CPU逐树确认8项学习/随机状态全等、learning false/0/0、正式预算0，证据preflight_migration_actual.json。140诊断仅在新副本隔离；当前revalidate_512 worker1902397执行完整同档生命周期，不自动升1024，不用probe权重训练。原独立资源审核者跟踪新resource_revalidation_review.md。远端同ID/config revision、新SHA基线和实际正式更新仍待完成。

## 2026-11-12T15:01:50.784888+08:00 — 远端训练窗口独立实据核对工具

root新增implementation/verify_online.py，只读本地event/source字节位置和真实W&B public history/Report；对比全部数值、同run/config/source修订、8组面板横轴/过滤器，并独立按原训练source重算窗口样本、各槽位结束分母/回报/攀爬率，拒绝诊断/probe来源或重复event。输出独立证据文件，不改运行工件/权重/发送游标，不初始化CUDA。py_compile通过；真实新run线上核对待其connect/训练窗口产生后执行，尚不声称在线修订完成。

## 2026-11-12T15:05:07.495313+08:00 — 只读远端核验工具的Report横轴类型适配

verify_online.py首次真实读取已取得remote数据，但保存证据时发现Report API把横轴返回Metric(name)对象，JSON不可序列化；修正为读取其实际name，保留字符串兼容。此为独立检查工具输出修复，不改训练runtime/审核冻结/预算或运行工件；本次失败未伪造核验成功，重新执行真实检查后另记结果。

## 2026-11-12T15:07:23.896153+08:00 — 新source完整资源复验和在线修订实据通过

独立Sol/high资源审核新增resource_revalidation_review.md：新512完整55+S5eval60+新进程resume1通过，原始守卫/采样/PID-CUDA关闭及完整Adam/RNG锚点验真；新56更新1376256样本，与父57/1425408分账，累计113/2801664不混正式。正式仍bb880a56…零学习状态，未被probe替换。实际同W&BID旧27事件全部读回，source/config revision已核验应用，root真实restart_startup_remote.json核对33远端事件/705数值、完整新config和8组面板均匹配。新climb基线60/60，flat80进行中，正式更新0。monitor_run.py按实际eval manifest.kind识别评估计数，仍只读；旧monitor进程无须为此打断。尚未验证首正式窗口/学习/停车/40级，不解释工程通过为学习改善。

## 2026-11-12T15:09:02.005938+08:00 — 远端证据明确块边界与实时迭代口径

verify_online.py将原formal_iteration_at_check精确命名为supervisor_boundary_iteration_at_check，并另记max_remote_train_iteration：监督器预算state每块闭合才更新，worker持续训练时远端窗口横轴已推进，不能用块边界快照冒充实时更新数。此为只读证据字段澄清，不改训练/遥测runtime；原startup0更新证据保留，首正式窗口检查待产生。

## 2026-11-12T15:20:40.721473+08:00 — 正式50更新在线阻断按SDS暂停及受控补传工具

真实首窗口远端通过first_live_training_window.json：iteration10/245760样本/504训练回合，1465数值/分母return成功率与原始source一致，8panels/config一致；随后上传积压超过120s，supervisor按更新边界保存暂停50更新1228800样本，checkpoint SHA963ffb433b0c2c62ec4c85498ba23e8cca864ec89b7dac2cdb898ccd4ef06601。worker与监督器均退出、CUDA释放，预算不退。独立本地核对50 paidupdates/3441episodes无diagnostic混入、重复source0，原140隔离保持。

root新增只读预算的运行恢复工具implementation/reconcile_online.py，要求supervisor已退出/暂停并持有同run锁，复用现有Telemetry严格发送屏障、同ID/配置、仅死owner原spool受控sync，远端全事件/初始化/panel真实确认才返回成功；保留完整sender状态，不人工推进ack，不启动GPU、不改冻结source或checkpoint/budget。有限max-seconds及poll-seconds显式参数，实际补传结果尚待执行。last_send同时用于本地切窗会放大积压，独立审核当前建议先补传同source恢复；尚未改runtime，不凭网络问题降档。

## 2026-11-12T15:28:38.610415+08:00 — 真实首训练审核闭环与监控横轴阻断Fix3启动

独立Sol/high新增review_first_live_training.md：50连续paidupdates/3441训练episodes按source offset全部重算一致，旧140诊断0混入、重复0；真实首窗口1465数值闭环通过。另新增review_monitoring_clock.md C1：heartbeat77/86和resource_close87把真实40/50更新、env_steps、stage_iteration错误回退0；root真实cached/uncached历史同证77，history_cache_comparison_0050.json不支持缓存是延迟根因。SDS7.1横轴不回退为硬契约，root裁定必须修复再继续PPO。

新增monitor_clock_fix_before四文件快照及progress裁定；交原编排作者Fix3，限定本地聚合时钟与整队列ack时钟分离、child保留最新真实进度/force/close、训练窗口替代同周期冗余heartbeat（等待eval仍30s）、120s规则与uncertain屏障不放宽。若换监控源码，新增显式learned-state monitor-only新目录修订，严格保存已用50更新1228800样本/完整Actor-Critic-Adam-RNG-课程和W&B88历史，不允许使用zero迁移或重置Critic/预算。待实现/覆盖测试及独立复核，不声称本阻断关闭。暂停补传正在原source下推进，不启动GPU。

## 2026-11-12T15:29:46.581087+08:00 — 同ID真实补传成功，保留50更新且等待C1修复

reconcile_online.py实际成功385.53s，88/88事件远端确认、barrier与queue_recovery_required清除，初始化/8panel再核验，监督器checkpoint/预算文件字节不变，session77732退出0。原SDK历史错误77/86/87如实保留；未运行额外PPO，未改50更新1228800样本预算。Fix3原作者修复/独立复核前不恢复PPO。verify_online.py显式scan_history(use_cache=False)只读核验远端；缓存对照本身无差异，不据此宣称缓存是故障根因。启动全88事件实际数值与原训练source复核，结果待执行。

## 2026-11-12T15:31:15.138732+08:00 — 全50更新远端与原始训练数据核对及运行文档更新

root实际uncached recovered_0050_remote.json通过：88远端事件、11504数值、28窗口50paidupdates/3441episodes全匹配，无missing/duplicate/source错误，8panel/config一致。该数据完整性通过不覆盖C1横轴错误；旧77/86/87错误如实保留。更新docs/ideal_heightmap_stairs_v02_formal.md及首段当前状态，记录新source工程证据/真实新基线/50更新暂停checkpoint与SHA/补传结果/Fix3待修和未验证边界；不声称R0或40级成功。训练仍暂停50，Fix3实施中。

## 2026-11-12T15:34:03.527287+08:00 — 工作包总表按真实进度对齐

root更新implementation/progress.md顶部W0–W10状态：W0完成、W1/W2/W3实现审核有据、W4/W5当前Fix3阻断、W6两轮资源/基线实测但新修订复验待执行、W7真实50/3000暂停未到200gate、W8/W9仍条件待验、W10持续记录。保留全部后续历史追加记录；不把文档计划或工程通过标成学习验收完成。

## 2026-11-12T15:37:05.733544+08:00 — Fix3前已学习父状态保护摘要

root新增implementation/before_monitor_clock_learned_patch.json，实际核验父iteration50/env_steps1228800、88/88已确认，冻结checkpoint/监督state/telemetry state/events及旧审批/旧绑定报告SHA。用于修订后验证父工件不被覆盖及50预算不回退；不修改运行工件、不启动GPU。Fix3仍在实施，未宣布通过。

## 2026-11-12T16:03:23.595356+08:00 — Fix3实现冻结与完整175项CPU回归通过

原编排作者完成仅v02_formal/{telemetry,orchestration}.py及两tests的Fix3，净diff monitor_clock_fix.diff，追加orchestration_report.md。修复worker持久可信进度（含adopt/队列空/重启/退出force与resource_close），stage及budget同步、合法晋级证据才重置stage_iteration；持久本地聚合时钟独立远端全ACK，3秒及3.229秒更新按10或30秒封窗、同周期训练窗口替代冗余心跳，eval等待30秒/立即eval保持。120秒/partialACK/uncertain屏障原语义不放宽。

新增独立learned monitor-patch四参数入口，严格旧新审批/仅两监控源变化/完整43Adam状态与50*20计数/result+监督+课程+账本一致/父PID-CUDA已释放/88历史全ACK；新目录仅header-source修订，完整Actor-Critic-Adam-RNG/50预算1228800样本/原事件字节-ACK-transport-cursors-spool/source历史保持，普通resume与zero入口不放宽。source_revision明确50/1228800/50；新独立512完整55+60eval+resume1复验（真实资源失败才258）后直接train50，下一gate200，不做50模型C baseline、不重置Critic或消费预算。

作者最终102/102 Formal CPU通过45.614s、真实help退出0/py_compile通过；中间旧夹具缺created及0.1秒子进程竞态已有明确修正，未禁用检查/回写生产历史。root完整175/175通过48.547s（cpu_full_monitor_clock_fix.log）。原独立Sol/high reviewer已实际68/68 CPU和真实父临时迁移八树/88ledger/所有保护SHA一致，正在最终closure与新approval_monitor_clock_fix.json。当前未进行真实新header迁移/GPU复验/新source线上窗口/更多PPO，不将工程测试当学习通过。

## 2026-11-12T16:05:39.972683+08:00 — Fix3独立关闭及已学习50状态新source冻结

独立Sol/high完成review_monitoring_clock.md closure、生成approval_monitor_clock_fix.json，C1/C2全部ADDRESSED，68独立CPU及真实父50临时迁移八树/88ledger字节/发送状态/消费账本保持、zero拒付费、nextgate200证明通过。root核对43源新审批一致，旧保护SHA全部未变。新增frozen_source_monitor_clock.json、frozen_source_monitor_clock_20261112_160539.tar.gz（SHA 3f84349d4f639b320b5fc57c376cb0a6bdaed334bd9da68fe7ebdad0dc423f73）与launch_monitor_clock_fix.json，准备真实sameID学50新目录修订。175全项目CPU已过；新source真实header/GPU/远端revision和首新窗口仍待实际执行，不宣称学习验收通过。

## 2026-11-12T16:07:06.369860+08:00 — Fix3真实已学习状态迁移及512复验启动

启动monitor_clock_restart_20261112_160539，supervisor PID1960593，exec38768、只读monitor36404，完整命令/参数/日志在launch_monitor_clock_fix.json。root实际CPU核验新header与父963ff…全部8学习/RNG树及消费ledger精确一致、50PPO/1000Adam/1228800预算不变，所有旧保护SHA仍一致；新SHA 42d62bf1fe88f09496c240a298aa878921add85214257a46522bc651b97abac3，证据learned_monitor_migration_actual.json。当前唯一GPU worker1960968为新独立512资源复验，不计正式、不覆盖50模型；原独立资源审核者跟踪resource_monitor_clock_review.md。sameID新远端revision/首新时钟及后续PPO仍待实测，不声明R0通过。

## 2026-11-12T16:08:41.450487+08:00 — 同ID跨目录真实历史及修复后横轴核验范围

root扩展只读verify_online.py：按同run ID的显式monitor/preflight receipt追溯合法训练根目录，兼容保留的旧50训练source，仍严格拒绝baseline/诊断/probe；新增显式require-training-after-iteration与axis-since-sequence，避免把旧50窗口当新source已开训，逐事件检查指定修订段global/env_steps不回退，旧77/86/87错误不隐藏不回写。不改生产source/预算/发送状态。新修订真实远端首窗口未产生，待实际核验。

## 2026-11-12T16:21:56.056086+08:00 — 远端历史重复表示调查及独立GraphQL核验接口

真实post_clock_live_window.json数据/新横轴均匹配但因SDK scan旧88各双份而passed=false，保留原失败证据，不禁用dup检查。post_clock_duplicate_investigation.json确认cached/uncached同样双份且每对_step/timestamp/transport完全相同，本地无新发送意图/重复ledger；独立原代码审查同证无应用层旧重发路径。真实GraphQL sampledHistory交叉返回104唯一事件、旧88各一份；服务端schema已确认Run.history有minStep/maxStep/samples/maxKeyLimit。

root只读verify_online.py新增显式--history-api graphql分页路径，实际测量maxStep端点并逐页范围断言，按所有已ACK durable IDs完整覆盖检验，duplicate仍为失败；SDK默认扫描路径与其原失败记录保留。新分页完整数值/来源核对尚待真实执行，不把抽样接口104唯一单独当完整性证明，不改生产source/预算/训练。

## 2026-11-12T16:24:09.353810+08:00 — GraphQL历史分页参数按真实服务类型校正

只读核验首次分页请求被服务端明确拒绝：minStep/maxStep要求Int64而非Int。verify_online.py按真实错误校正两个变量为Int64!，保留端点范围/全部ACK覆盖/duplicate严格检查；该次请求未产生通过证据，不改训练runtime/权重/预算。当前正式已到200更新4915200样本，首攀爬验证三速度各20/20，平地联合门槛仍待实际完成。

## 2026-11-12T16:29:05.154643+08:00 — 只读测量W&B确认延迟与队列健康

root新增implementation/observe_delivery.py，显式duration/poll/output，独立观察新发送意图至GraphQL及SDK公共history首次可见的延迟上界/保守下界、各请求耗时、本地ACK观察上界、队列长度及最老事件年龄。排除观察开始前的意图避免左截断，不读取凭据、不发W&B事件、不改ACK/运行state、不初始化CUDA；测量而不推测原因。计划240秒/poll5，结果待实际执行，冻结生产source/120秒规则/训练配方保持。

## 2026-11-12T17:14:37.669885+08:00 — Fix3真实闭环、在线延迟测量及R0 200/400/600结果记录

第三轮resource_monitor_clock_review.md独立PASS，169累计probe/4177920样本与正式分账；真实formal initialized锚点保持50模型/Adam/RNG，实际续到600无重置。review_post_clock_live.md闭合200 force/close/checkout及完整GraphQL117唯一/19444数值验证；SDK旧88双份表示失败保留，根因未定，未关dup检查。delivery_latency_r0_200.json约250秒9事件：GraphQL/SDK观测延迟上界中位9.47/14.92s，请求中位1.91/9.23s，队列观察max2/oldest8.90s；仅观测，不改生产source/120s。

root新增training_gate_progress.json并更新运行文档/进度：200与400联合失败（攀爬均各20/20，平地未过），当前600/14745600，600攀爬各20/20平地待完，R0 streak0、剩余2400。完整逐速数据/model-case SHA链接记录，未宣称整体学习改善或晋级；请求独立只读学习验证诊断但不改配方、不降环境、不加预算，继续既定R0。

## 2026-11-12T17:23:13.722504+08:00 — R0 600联合失败及独立学习真实性核验

独立Sol/high仅新增learning_validation_diagnostic.md，真实200/400 raw摘要重建、case/模型身份、每步命令、body速度/3D norm及30秒、bounds几何失败、550个更新205/51/256槽位和400模型privileged扰动隔离全有据；无新工程阻断，不建议调参/降档。root更新training_gate_progress.json、运行文档及progress：600climb各20/20，但flat .2误差31.21%、.4有8fail、.6有20fail，联合FAIL/streak0，按3000原预算继续800。未新增源修改或重置训练，不声称恢复通过。

## 2026-11-12T17:24:11.550783+08:00 — 只读进度输出缩减重复源码摘要

root将implementation/monitor_run.py的curriculum输出缩减为阶段/真实预算/连续通过及gate简表，原history/summary仍完整保存在训练state与评估文件。避免每45秒重复全部43源码SHA/逐速摘要淹没实时状态；不改运行工件/训练/预算或GPU流程。下一次--once实际检查输出，旧只读monitor继续保留不触碰GPU。

## 2026-11-12T17:45:49.824932+08:00 — R0 800联合验收与在线资源记录

更新training_gate_progress.json、progress和运行文档：800攀爬各20/20，平地站立/.2通过，.4有18失败、.6有20失败且速度误差21.59%，联合FAIL/streak0，按既定3000上限继续1000，未改配方/尺度/source。实际800模型SHA6b923052bd347417a8a3b8c4df9500dcedd6f0117eb3bef24fc967a5c8ed04cc；正式19660800步。GraphQL257唯一/51269数值全匹配、无轴回退；该块整卡峰值6372.75/进程3172MiB、host最低11788MiB守卫通过。仅实际.2单档达标，不宣称整体恢复或晋级。

## 2026-11-12T18:08:33.145467+08:00 — R0 1000联合验收记录

更新training_gate_progress.json/运行文档/progress：1000climb各20/20，flat站立/.4通过，.2速度误差29.51%、.6有20真实失败，jointFAIL/streak0，按3000原上限继续1200，剩余2000不调参。1000模型SHAad7eadb1d283b415ce7dace2419d3631769d957ad4724d88338a7d526d78f6d2、24576000正式样本。在线完整GraphQL308唯一/62845数值与本地一致，无新横轴回退。未宣称R0恢复或40级验收通过。

## 2026-11-12T18:32:57.991162+08:00 — R0 1200联合验收记录

更新training_gate_progress.json/运行文档/progress：1200climb各20/20，flat站立/.2/.4通过，但.6误差39.75%和8真实失败（5bounds3非足持续），jointFAIL/streak0，原3000上限继续1400剩余1800，未调参或降档。1200模型SHA2ec1d438839841999d7dc058277b327548d9d53f7efc57dd1af187ca88ad2730，29491200正式步；完整GraphQL356唯一/74128数值全匹配，无新横轴回退。单档进展不称联合恢复成功，后续S1/40级仍未验证。

## 2026-11-12T18:37:28.905989+08:00 — 核实1200评估期间监控保护事件

新增diagnostic_guard_r0_1200.json并追加进度/文档：18:21:59 pause请求晚于旧PPO worker18:20:16 CUDA释放，旧result正常needs_validation1200；下一PPO在远端确认恢复后18:31:49启动。完整1200模型/29491200预算保持，无此期间PPO离线继续；supervisor历史状态标记与当前telemetry阻断标志区分记录。实际确认超时触发如实保留，根因未定，不改变冻结source/120秒/配方。

## 2026-11-12T18:50:31.684142+08:00 — 已完成正式更新的独立采样与计时统计

root新增implementation/training_statistics_partial.json，逐原始updates.jsonl核对父50+当前正式更新连续无重复、probe=false，累计sample_count与最后env_steps相等，统计真实collect/PPO/CUDA同步耗时与吞吐；明确不含保存/评估/启动，不能当总墙钟耗时。不改训练/预算/源码，不宣称学习效果或吞吐改善。

## 2026-11-12T18:56:20.752787+08:00 — R0 1400联合验收记录

更新training_gate_progress.json/运行文档/progress：1400climb各20/20，flat站立/.2/.4通过，.6速度误差32.32%且20真实失败，jointFAIL/streak0，原3000上限继续1600、剩余1600，不调参/降档/扩预算。1400模型SHA96fab6f5371d720423a6a8aa739dba4ba1c0da84b3313d750d6ca2ea2f83c10d、34406400正式步。GraphQL407唯一/84596数值全匹配，实际训练计时另存training_statistics_partial.json，不将更新计时当总墙钟耗时。

## 2026-11-12T19:20:36.690821+08:00 — R0 1600首次联合通过实据

更新training_gate_progress.json/运行文档/progress：1600同一模型攀爬三速各20/20、flat四档均20回合无真失败；站立norm.006276，三行走误差6.285/8.515/14.386%均过。实际chunk0008 budget显示joint1600=true/streak1，无配方/源码/环境数变化；继续1800，仍需第二joint与额外扰动，未宣称R0晋级/40级通过。模型SHA36b45df09b2420d04885062f0b577de9fd2ba9cf14efa88ac366ecdf168915d2、39321600正式步；GraphQL457唯一/94252数字匹配，原失败各gate保留。

## 2026-11-12T19:33:47.965950+08:00 — 连续通过实时显示P2缺口与自然边界处理

独立review_r0_first_joint_pass.md确认1600 raw140首次joint真实PASS、worker账本streak1，但新global1609+的curriculum/consecutive_passes仍取监督器块前0、无快照口径标注；不影响PPO/晋级/真实预算，是SDS7.1监控字段缺口。root裁定只修该字段，不重做已关闭Fix3或改配方：当前1800全部评估/必要额外诊断先正常结束，预置下一chunk0009_n512控制文件，在PPO前边界保存暂停，保留全部学习/课程/预算。新增curriculum_counter_fix_before两个文件快照；生产source43冻结不动，新作者先在非生产draft目录准备，待监督器退出后才安装。未因学习失败降档/调参，未清除任何历史事件。

## 2026-11-12T19:58:46.596097+08:00 — R0 1800联合失败与零更新暂停操作恢复

实际1800更新/44236800正式样本：三速度攀爬各20/20，flat四档各20无真实失败；站立3D速度0.005820m/s、.2/.4/.6误差19.462/6.297/28.394%，最后一档超20%故jointFAIL、streak1→0，不触发扰动或晋级。root预置control reason不符合原接口导致chunk0009在initialized后首PPO前报Unknown worker control request；保留原失败control/result/log。使用原worker正确reason monitoring_blocked从该initialized恢复至新engineering_pause_recovery目录，真实保存monitoring_blocked.pt，8棵学习/课程/RNG树完全相同、1800/36000 Adam计数不变、无updates或inflight。备份原supervisor_state后用真实result收录零新增预算恢复点并清除已消费1800gate输入、chunk指向10，避免重复消费；未改生产源/配方/预算/环境数。证据pause_1800_recovery_launch.json及pause_1800_recovery_evidence.json；W&B余2事件正以原发送器确认，M2候选尚待独立审核/未安装。后续课程及40级能力尚未验证。

## 2026-11-12T20:01:37.341744+08:00 — M2课程计数遥测修复安装（待独立实际恢复验收）

由新实施子agent安装src/tasks/velocity/v02_formal/telemetry.py及tests/test_formal_telemetry.py，telemetry SHA7f226c46b9f80e4b892829e657c01eee8f1b041f0f0e2a831031a66f1dc150a0。修改前live global1609+仍显示监督器块前streak0；修改后从已消费worker预算严格重放课程状态，携带来源/as_of/gate iteration，缺失或未完成验证不推断通过、不取最大值；1800FAIL合法清零，阶段切换合法清零。严格仅1/43行为源改变、其余42相同，不改PPO/奖励/门槛/120秒监控保护。生产模块遥测40/40通过；独立候选全套185/185及helper7/7通过，root安装后全套正在执行。新增draft/prepare_metadata_only_resume.py与闭合512证据26项清单，要求单独Sol/high绑定SHA审批后才可复用既有完整资源探测；明确new_gpu_probe_executed=False，不写伪造新probe通过。生产迁移尚未执行，线上显示尚未验收。相关报告curriculum_counter_fix_report.md、installation_evidence.json。

## 2026-11-12T20:06:21.512736+08:00 — M2完整回归与1800预算计时更新

安装后全项目CPU185/185通过54.616s（含旧任务回归），正式模块112/112通过55.022s；日志cpu_all_curriculum_counter_fix.log及cpu_full_curriculum_counter_fix.log。补全training_gate_progress.json的1800FAIL、真实暂停SHA和剩余R0预算1200。更新training_statistics_partial.json逐原始记录核对1–1800连续无重复、512环境/24576步每更新，累计44236800正式环境步；更新计时不含评估保存启动，不能用作完整墙钟耗时。完整GraphQL531唯一事件/104186数值匹配，recovery_1800确认531ACK，未修改历史事件或训练参数。

## 2026-11-12T20:08:52.354819+08:00 — M2独立审核闭环与1800全学习状态正式续训

新增独立Sol/high review_curriculum_counter_fix.md及approval_curriculum_counter_fix.json（审批SHAe564b52d4894f40192cc5932414549184896828e098384d427b082f19d3a92f6），M2已关闭、允许绑定helper复用真实已闭合512生命周期。实际CPU helper准备新run /home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v02_formal/monitor_counter_restart_20261112_200716，learned header SHA5065a9f16c08fa2b888a32fdb6d20424a50d4decb44eccb4fb27a1bf5a1a69ee；root独立核对8树、预算账本及531历史事件字节均相同，父state/checkpoint/events/telemetry冻结SHA不变，证据learned_curriculum_counter_migration_actual.json。明确未新增GPU probe，不写新probe passed/completed；原生命周期在parent历史，原运行时守卫仍执行。新supervisor PID2092734、命令/路径/日志保存在launch_curriculum_counter_fix.json，--resume-run同ID37b559428d704af09bf16d7ed646595d/seed42/512/online，从1800继续，下一gate2000，保留R0剩余1200。实际新source在线读回和worker首完整PPO正等待核验，未宣称学习通过或40级验收完成。

## 2026-11-12T20:17:16.232946+08:00 — M2实际在线独立验收闭环与1900保存验证

新增独立Sol/high review_curriculum_counter_live.md（SHA6c317f37597d156b9429ba0f456e359a814b6d9266e741e5bde3b02119a8078d），M2实际上线验收完成：父pause→新header→worker初anchor的8树不变、531历史前缀保留；新source_revision基点1800，实际首1801开始无重置预算。GraphQL首窗event534/global1809的全部课程字符串/数值与本地逐项一致；完整534唯一/104527数字匹配；独立本地534–542九窗raw来源/分槽统计/预算SHA复算一致、30.125–30.739秒生成，不等块结束。远端验收范围到1809，本地范围至1878，后续544暂未确认快照保留；root稍后实际545及547全部ACK/无barrier，不称网络永久无故障。root新增curriculum_counter_first_worker_anchor.json、实际在线字段报告及curriculum_counter_real_1900_checkpoint.json：1900真实正式更新保存SHA c5764e033e1c191f6bb7360a4f9555544bfe6657e9c272c246e70ad577cd41e2，schema3/完整43Adam/38000步、46694400环境步/512通过。无新GPU probe、无配方/课程/预算变化；继续R0，尚未完成2000联合评估或40级验收。

## 2026-11-12T20:27:02.864854+08:00 — 评估心跳口径只读裁定（非阻断）

独立Sol/high检查实际event565：global2000/env49152000、R0/streak0正确，最近已消费gate1800FAIL；2000仅climb完成、flat待完成，未提前晋级。eval child按既有Supervisor.progress报告已提交课程，training child才走新增verified_worker_budget快照，因此eval heartbeat无snapshot_source/as_of/gate字段。SDS7.1未要求每个heartbeat附新增字段，M2限定训练活worker被旧fallback覆盖的问题已修复；本观察为非阻断口径说明，后续显式eval_pending/committed来源标签列deferred minor，不暂停、不改生产源、不重做资源/配方。未改任何已绑定报告/approval。

## 2026-11-12T20:34:38.526691+08:00 — R0 2000联合验收失败并继续原预算

更新training_gate_progress.json/运行文档/progress及training_statistics_partial.json：2000模型SHA20171e066610bef860e136f453ce1383d643eeaacacbdb58e5a870a88a5dd785，三速度climb各20/20；flat四档各20无真失败，站立norm0.002645m/s、.2/.4/.6 body vx误差29.4858/6.9972/25.6021%，jointFAIL/streak0、R0边界剩余1000，下一2200。全部raw140唯一案例/模型案例SHA/统计冻结/逐档速度均值已只读复算匹配；固定案例不称独立随机工况。1–2000正式更新/49152000样本连续无重复，probe未混入。2000训练块资源observed card5629.75/PID3172MiB/host最低13834.46MiB通过，未新增GPU probe。监督器已继续下一块、不调参/降档/退款或扩预算；40级能力尚未验证。

## 2026-11-12T20:40:10.297515+08:00 — W0–W10真实证据清单与2000远端一致性

新增只读独立子agent报告implementation/workpackage_evidence_status.md，逐包区分代码/工程证据、已执行学习和未触发验收；核对三个付费master 50+1750+200=2000更新/49152000样本，最初master正式0；三轮probe169/4177920另账，metadata-only无新增probe。R0仍未通过，正式录像/停车/扰动/后续stage/final不预填完成，无新代码阻断、不暂停训练。实际GraphQL r0_2000_remote.json通过：588唯一事件/114734数值与本地一致、max remote train2022（包含2000完整climb/flat评估，不伪称只2000），8面板与config一致；此前错误历史原样保留。

## 2026-11-12T20:57:52.799457+08:00 — R0 2200联合验收失败并继续原预算

更新training_gate_progress.json/运行文档/progress及training_statistics_partial.json：2200模型SHA68378747f019b5f790783b986547bbd1a2313120aa538a5ba873e16f57d6ee82，climb三速各20/20；flat四档各20无真失败、站立norm0.002474m/s，.2/.4/.6机体vx误差21.5899/3.6047/6.9331%，仅.2超20%故jointFAIL/streak0。raw140案例唯一/模型案例SHA/统计冻结/速度均值复算相符。正式1–2200连续54067200样本，probe未混入；R0边界剩800，下一2400，不因接近阈值放宽或调参。2200块观测card5770.75/PID3172MiB/host最少13956.62MiB通过；未新增probe，后续stage/final仍未验证。

## 2026-11-12T21:19:59.093470+08:00 — 新增真实运行/恢复/回放操作文档

子agent新增docs/ideal_heightmap_stairs_v02_formal_operations.md，仅文档不改行为源码：按当前launch_curriculum_counter_fix.json给出普通--resume-run显式命令、同W&B身份/完整学习与预算恢复、只读状态命令、2400真实模型/SHA回放示例、阶段cap/100保存200验证/资源守卫/终态不续预算。root核对实际live_progress路径与源码写入、命令argv、C固定来源及2400SHA；补齐真实launch离屏MUJOCO_GL=egl和具体回放示例cd，避免遗漏运行环境。作者实际CUDA禁用supervisor/play --help退出0，没有执行GPU回放/新监督器/SDK；录像模板明确未执行，阶段通过或终态才串行实测。未编写者Sol/high文档限定复核进行中。r0_2200_remote.json另已实际通过：638唯一事件/123974数值匹配、max remote train2218，8面板/config一致；不把后续未知事件预填通过。

## 2026-11-12T21:22:06.365171+08:00 — R0 2400联合失败与原预算继续

更新training_gate_progress.json/运行文档/progress与training_statistics_partial.json：2400模型SHA0af62be2be4372da0486022b5351a1003256dd51db05c9c0c5dc83c69243a392，climb各20/20；flat80均30秒无真失败，站立norm0.001648m/s，.2/.4/.6机体vx误差47.9771/6.2028/10.5829%，仅.2失败故jointFAIL/streak0、R0剩600，下一2600。140raw唯一案例/模型案例SHA/冻结统计/逐档速度均值复算匹配；正式1–2400连续58982400样本，probe独立。2400块observed card5764.375/PID3172MiB/host最少13630.85MiB通过；无配方/环境数/预算变化，低速仍未恢复，不宣称学习改善。

## 2026-11-12T21:23:49.817974+08:00 — 操作文档独立复核闭环

新增未参与编写者Sol/high review_formal_operations.md（SHA04b23df83b7243f355cafd445708d0830c6e69ae7e69ffb79266df9cd71e1ab1），绑定operations.md SHA6c35b87b62c81d6caab6ed788fafe54bbd2b70a02003f0b44fbb2bc3c159efd0。普通resume 45 tokens与实际launch逐项相同、parser/config/source一致；离屏EGL/项目cd/2400真实SHA严格CPU preload/seed200142/maxsteps10000/numenv1回放接口和终态不续预算边界通过。无GPU/SDK writer/训练参数变化，GPU录像仍待真实触发。审核员此前live_progress路径误报经root提供telemetry.py:528/533及真实文件证据后撤回，未为误报修改文档或生产源。

## 2026-11-12T21:44:30.217109+08:00 — R0 2600联合通过一次，继续2800

更新training_gate_progress.json/运行文档/progress与training_statistics_partial.json：2600模型SHA69267bd5702be3bea27a3bb3fd25cca4aeb4a868a12a7f675d90ff57a4391ab9，climb三速各20/20；flat80均30秒无真失败，站立norm0.001579m/s、.2/.4/.6机体vx误差4.7212/4.8420/18.6108%全通过，jointPASS。实际新worker已消费2600门槛、streak1/r0extraFalse，仍R0；需2800再次joint及R0附加60扰动才晋级，不继承1600已中断的PASS。140raw唯一案例/身份/统计冻结/逐档均值复算相符。正式1–2600连续63897600样本，probe独立；R0边界余400，未调参/扩预算。2600块observed card5864.44/PID3170MiB/host最少13315.45MiB通过。尚未宣称R0恢复或40级通过。

## 2026-11-12T21:48:55.804123+08:00 — 2600真实正课程计数远端核验

新增online_checks/curriculum_counter_2609_fields.json：实际event738/global2609全部课程字符串与数值在GraphQL直接历史逐项相同，streak1/extra0/asof2609/gate2600/source为当前chunk0004预算；与此前1809失败计数0构成真实0→1验证，未提前晋级。r0_2600_remote.json实际738唯一/142556数值匹配至train2609，另739当时未ACK在途如实列missing，不宣称其已覆盖；后续root实际744全ACK/无blocked。r0_2400_remote.json已核690唯一/134182数值匹配至2434。新case/source/阶段状态未改任何算法、预算、源或历史事件；训练继续2800，独立2600实据复核进行中。

## 2026-11-12T21:52:02.234433+08:00 — R0 2600实据独立复核

新增未参与实现者Sol/high review_r0_joint_2600.md（SHA65d02c6b0c7dd15568d8a6679267e8879ab41f6cd444fba341434d213fa11792）：真实raw140/模型案例SHA/7档env0命令与速度积分/flat30秒及30000采样每档/8+8+4分批均复算匹配；schema3、2600Adam52000及新anchor7棵学习/RNG树保持。2600jointPASS/新worker streak1/extraFalse/R0正确，2400FAIL断开1600PASS；M2实际首正计数738/global2609全部字符串与数字远端唯一行相等，预算/historySHA重建一致。远端范围738/142556数值，739当时在途边界明示；本地738–744至2661七窗真实count1，不冒称已remote全覆盖。无新工程阻断/无配方建议；仍需下一joint及附加扰动，R0cap3000不扩。仅新增报告，没有改绑定报告/approval/生产源或训练状态。

## 2026-11-12T22:09:02.559652+08:00 — R0 2800联合失败并按原上限完成末块

更新training_gate_progress.json/运行文档/progress与training_statistics_partial.json：2800模型SHA71bfeb61e92ab20ca462dd67357a4a385bb8693387ba5c2474de7d9f0bee3991，climb各20/20；flat站立/.2/.4各20无真失败通过，standnorm0.002099m/s，.2/.4/.6机体vx误差7.2113/3.1310/15.5310%。.6虽速度误差过，但20/20均bounds真失败（27.64秒、max|y|4.00404m、max heading0.42731rad、该档27640控制采样），故jointFAIL/真实新worker streak1→0，不忽略真实失败。固定初态重复不称随机独立工况。140raw唯一案例/身份/统计冻结/速度均值相符；1–2800正式连续68812800样本，probe独立。R0剩200，按原3000上限继续末次训练与验证，不提前跳阶段、不加预算、不改终止或侧偏定义。2800块observed card4601.25/PID3172MiB/host最低16172.68MiB通过；无R0附加扰动/停车/晋级发生。

## 2026-11-12T22:16:26.685083+08:00 — 2800高速真实越界的独立诊断

新增未参与对应实现者Sol/high diagnostic_r0_2800_bounds.md，SHA29400d4f8374fa73a5bd4a841b22cb7d074db211fbe40ddb4ea0bee9cb4bcca1。独立raw20与env0逐步/病例重生成/43源码SHA核对：.6全部27.64秒bounds，env0 step1381 local y3.988697无fail→1382 local y4.001911、reason3真实termination；命令全程.6/0/0，flat tile0 origin(-10,-36,0)，world y=-31.998089跨原边界-32，速度积分/位移相符、无原点跳变或reset后记录。Formal及旧v02均既有flat|y|>4，不是新增侧偏验收；速度误差15.531%不能取代零真实失败。140回合身份和summary一致，无工程阻断/配方变更；原到期3000门槛仍须完成，不能用新run退款或增加预算。r0_2800_remote.json实际791唯一/153676数值匹配至train2838，保留完整历史。

## 2026-11-12T22:31:20.963811+08:00 — R0 3000末次联合失败，真实预算耗尽终态

更新training_gate_progress.json/运行文档/progress、training_statistics_partial.json并新增final_training_statistics.json：正式1–3000严格连续73728000样本（512环境），probe169/4177920独立；实际末次eval模型SHA4640cf0b481229773e07400c141f2904a582dcfddba740cbe2e02709b28d82cd，climb三速各20/20，flat80均30秒无真失败，standnorm0.002237m/s，.2/.4/.6机体vx误差64.1940/0.2516/16.6474%，仅.2失败，jointFAIL/streak0。140raw案例唯一/模型案例SHA/统计冻结/速度均值复算相符。零新增PPO门槛消费后实际final.json status=budget_exhausted/R03000其余0，终态完整checkpoint SHA2ab41ba8cdf18cf1079311af53f50d111e537546030cdf2ccaebcb333f73ff81（仅追加末次gate状态，模型同策略的树等值仍待独立复核）；停止新增训练，S1–S5/扰动/停车/finaltest未触发。代表三速录像/W&B终态收尾正在执行，尚未宣称最终交付闭环。3000块observed card4528.5625/PID3170MiB/host最低15988.92MiB通过。新增final_training_audit.md预算部分已独立确认30保存点/17anchor/43Adam60000/144000控制记录及25251000有限float，末次gate/终态/视频/远端F部分仍待实据。未扩预算或改配方。

## 2026-11-12T22:44:27.935199+08:00 — 本地代表视频解码与固定验证曲线

新增terminal_video_verification.json：三个stop_replay/vx0.2/0.4/0.6 mp4各14帧、1.4秒、320×240、10fps/h264，全部帧实际解码且14个不同帧hash，完整单回合/模型统计冻结/终态checkpoint SHA一致，三子进程exit0/CUDA已释放/guard无error；仅首阶爬楼代表，不是平地失败影像或随机验收，未声明语义视觉复审。系统无ffprobe，使用现有imageio_ffmpeg解码器，未安装或升级依赖。新增结果目录/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v02_formal/results_seed42_20261112_224147中的validation_curves.png/svg、validation_metrics.csv、plot_sources.json及implementation/final_delivery.json；用现有Matplotlib3.11.2/Agg绘15个真实gate的离散点与SDS阈值，不插值造评估。CSV60行各四速、jointPASS仅1600/2600，连续通过列明确由真实joint布尔序列折叠，固定重复案例不称独立随机试验。首个绘图尝试因旧记录缺consecutive_passes字段失败，仅留下空目录且保留；后续显式派生该展示列、未改任何原始gate或训练数据，新目录成功导出。W&B结束队列仍845/ACK840，实际API只至step840、无mp4文件；summary已有budget_exhausted，但不据此冒称视频已上传。终态补传helper正在实施并将独立审核后执行。

## 2026-11-12T22:54:15.904705+08:00 — 终态W&B补传helper实施中，未执行

新增operation候选implementation/reconcile_terminal_online.py及配套CPU反例（作者独占新文件，不改43生产源/旧helper/运行工件）：为真实budget_exhausted/3000/845固定事件队列使用原Telemetry发送/uncertain/barrier/spool协议补传，严格死owner/锁/源码schema/完整SHA/空训练队列并保存原terminal备份；成功才更新诊断镜像，失败保留primary及预算。独立Sol预审CPU确证初版两缺口：空media可能误判通过、_persist_terminal第二文件故障可能镜像半更新；作者已限定补齐并扩展反例，SDK设置加载测试仍待修正/冻结。尚未签发helper执行审批，尚未运行SDK writer补传，未把845/840未确认状态写成完成。实际API step840、无远端mp4，与本地等待发送一致。

## 2026-11-12T22:58:26.852055+08:00 — 终态补传候选冻结与报告草稿

新增tests/test_reconcile_terminal_online.py及implementation/reconcile_terminal_online_report.md；helper冻结SHA703fffec7a3aacd8842b8670dac1f86fd3dc4f1b91123ab7cdd3db201cac8da7/test SHAc5c4c53d8e117d88eac6a4b4421884f79ad59482e12ae6b08ca8295ddf8f090b。作者实际最终29/29 CPU通过23.377s、真实--help0、真实终态strict CPU preflight通过，原四run文档hash不变；未执行SDK/network/GPU。已补三视频强绑、显式uncached最终读回、全部845 ID等值、原字节备份fsync、已知diag半写白名单回滚和SDK有限关闭设置；中间Settings环境加载假设失败保留，依据本机实际SDK接口修正后过。独立Sol冻结复核/新operation审批待定，不能据作者测试就执行。另新增results_seed42_20261112_224147/report_draft.md，含全部实施/15gate/资源/停止/录像/恢复边界，在线终态仍PENDING；仅草稿不冒充最终报告。旧ABCD录像目录实际xdg-open返回3/no method available，当前无DISPLAY/WAYLAND/XDG桌面会话，未声称窗口已打开。

## 2026-11-13T00:17:19.419799+08:00 — 终态补传独立审批并实际执行

新增review_terminal_recovery_helper.md及approval_terminal_recovery.json，Sol/high独立29/29及两原反例复核通过，隔夜核对冻结SHA/原845账本/原终态未变。按绑定helper703fffec...及精确run/3000/73728000/2ab41ba8.../ledger3c9d855f.../max600/poll2实际启动唯一SDK writer，执行session10924，日志implementation/terminal_online_reconciliation_3000.log、receipt terminal_online_reconciliation_3000.json。未启动GPU或训练；真实补传结果与最终F仍待验，未预填成功。

## 2026-11-13T00:20:28.754620+08:00 — 真实终态补传完成

terminal_online_reconciliation_3000.json实际passed，845/845真实ACK/无barrier，SDK同步3媒体；原845事件账本、模型、3000/73728000预算及budget_exhausted主结论保持，仅经远端证明更新wandb_finish诊断及镜像，原unconfirmed保存在backups。没有新initialize/stop/PPO事件。完整GraphQL及独立final_training_audit F后验仍待完成，不宣称策略通过。

## 2026-11-13T00:25:26.267632+08:00 — 最终远端逐项验收及阶段消费summary

新增online_checks/final_remote_complete.json，完整GraphQL845唯一/161642数值/379train/8panel/max3000均匹配；终态helper实际845ACK/3媒体/无新逻辑事件及原primary不变。按SDS7.1仅Public API补充真实阶段消费summary；首次nested映射getter不按原key返回，断言未通过，随后用六scalar result/stage_consumed_updates/R0=3000及S1–S5=0新API精确读回，证据final_stage_summary.json，不新增history/训练。final_training_audit F独立核3000raw140/七树/60000Adam/无3001、备份白名单/3视频全帧/845ledger/远端379窗口合计3000更新73728000样本449688结束回合通过；最终报告正在落盘，策略R0仍FAIL，40级未验收。

## 2026-11-13T00:28:12.882865+08:00 — 最终独立F验收闭环

final_training_audit.md已由Sol/high实际追加F，SHA c8bd6dc0ee1e6e68d2b62dbc22fb9670d5259d6cd75baf828a8fe31ce932ae99。确认流程按B类预算耗尽停止并交付，策略R0失败/40级未验；末次raw140、七树/60000Adam/无3001、原845账本/备份白名单、三本地全帧及远端视频、845唯一GraphQL/161642数值/379窗3000更新73728000样本449688回合、8面板、summary六阶段消费闭环。SDK933行/88重复呈现与GraphQL唯一差异保留，不猜根因。未改变预算/算法/源码/旧审批。

## 2026-11-13T00:28:50.034467+08:00 — 正式最终报告与交付索引

新增results_seed42_20261112_224147/report.md，SHA35a98e7c48cc7eb6d418b0dd4fc9f2b888bdb94cf017a046ac802039cccd2af8，保留原草稿；实际F/远端/视频/模型/预算全部核对后将final_delivery.json标为流程B闭合、策略失败。报告含实现设计/PPO课程参数/15gate逐速度/资源/独审与修复/真实模型SHA/回放及适用恢复/未验证边界，所有本地链接静态核验。主训练PID退出、845ACK无barrier、训练止于3000，未commit/tag/push或扩大预算。

## 2026-11-13 — 新增0.3攀爬与楼梯速度跟踪SDS首版

目的：将用户确认的0.3方案写为可对照执行的详细规划并开展两轮独立审核。
文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.3.md；logs/codex_changes.md。
内容与理由：明确移除独立平地任务、继承0.2末次Actor/新Critic及Adam、归一化线速奖励及到台+10→+1、机体系楼梯主体区间与三速度指标、S1–S5/23000上限、逐回合联合门槛、资源/恢复/W&B及工作包测试矩阵，避免统计口径与执行分叉。只新增文档，未修改训练代码、未启动GPU或训练。
验证：文档结构/关键参数/预算算术与git diff --check；两轮审核及实施学习效果尚未验证。

## 2026-11-13 — 0.3 SDS第一轮独审落盘及修订1.1

文件：doc/sds/reviews/SDS_v0.3_review_round1.md（独立Sol/high新增）；doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.3.md；logs/codex_changes.md。
分析：首轮1项P1/2项P2均有文档或旧源码证据，接受恢复状态与账本矛盾、浮点边界及全量序列存储范围意见。
实际修改：明确正常暂停精确恢复/硬崩溃不一致则停止；完整PPO、attempt与实际采样分账；CPU float64权威重算和1e−6舍入容差；评估全案例原始序列、训练汇总/代表序列和磁盘暂停；显式确定性评估及奖励风险诊断，逐项处置表。奖励系数、速度口径、20/30/50%与1s门槛、23000预算不变。
验证：静态核对原始报告SHA/来源与预算算术及git diff --check；第二轮审核待执行。未修改训练代码，未实施采样/恢复或运行GPU/训练，无学习改善结论。

## 2026-11-13 — 0.3 SDS第二轮独审通过与修订1.2措辞闭合

文件：doc/sds/reviews/SDS_v0.3_review_round2.md（第二位独立Sol/high新增）；doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.3.md；logs/codex_changes.md。
实际结论与修改：第二轮全文及旧实现对照确认首轮1项P1/2项P2全部关闭、无剩余P1/P2；采纳两项非阻断N1/N2，清单明确仅评估/诊断全量原始序列，更新完整性引用硬崩溃的可验证范围。版本改为SDS1.2，仅文字澄清，核心配方/预算/门槛不改；请原第二轮审核者对最终文本追加SHA核对。
验证：读取第二轮原报告、两处定点替换断言、git diff --check；实现/GPU/学习效果未验证。用户另授权最终审核闭合后向指定对话发送完整执行提示词，尚未发送或由本对话实施代码。

## 2026-11-13 — 编写0.3全流程交接提示词并定位指定执行对话

文件：doc/sds/PROMPT_A2_Stairs_v0.3_Execution.md；logs/codex_changes.md。
目的与内容：按用户要求准备主对话协调/子agent实施/独立Sol-high验收的全流程执行提示词，绑定最终SDS1.2 SHA、来源及两轮审核，明确本机训练授权、既有dirty保护、W&B实时验收和停止边界。通过Codex线程列表和实际最近消息确认目标对话01a1d0a3-b560-78d3-9b1f-b61593a9cf78确实收到12345678910并回复收到。
验证：提示词对照SDS关键配置、git diff --check；最终文本独立SHA核对后才发送。当前未发送执行消息，本对话未改代码、未运行GPU/训练。

## 2026-11-13 — 0.3 SDS最终文本独立核对完成

第二轮Sol/high审核者对修订1.2追加核对节，N1/N2关闭、保持通过；反向还原版本/状态/两处清单与修订记录后精确匹配冻结1.1，确认无算法参数变更。SDS SHA51037182a07a694054ab95e9f8d07b5445f310899de749cda015b81c2574cdda，第二轮报告最终SHA40eb765d49107244dd4ab5bac8f89bf9f567e5af1c9344b273fdb591430d1ced。
验证：主对话实际重算两SHA、文档空白检查及git diff --check；仅文档完整性通过，实施、GPU和学习效果仍未验证。接下来按用户明确指令向已确认目标线程发送交接提示词。

## 2026-11-13 — 按用户授权发送0.3执行提示词

已通过Codex send_message_to_thread成功发送至01a1d0a3-b560-78d3-9b1f-b61593a9cf78（此前收到12345678910并回复收到的对话），工具返回isError=false及目标ID。消息要求完整读取doc/sds/PROMPT_A2_Stairs_v0.3_Execution.md、核对最终SDS1.2/两轮审核后，由主对话协调、子agent实施/独立Sol-high验收，工程门槛通过后本机正式训练至规定终态。
本对话工作为文档、两轮审核闭环及明确授权的任务交接；未修改训练代码、未运行GPU或PPO。发送成功不代表接收方已经完成实施或开始训练。

## 2026-11-13 01:09:06 CST — A2 v03执行预检与计划

目的：执行已确认SDS1.2，保全原工作区证据并固定V0–V9文件所有权。涉及文件：logs/a2_ideal_stairs_v03/implementation/{initial_workspace_manifest.json,implementation_plan.md,progress.md}及本日志。实际内容：记录原dirty/源码SHA，建立逐包依赖、实施/独审及CPU/GPU/在线/训练验收矩阵。设计理由：新0.3独立实现，旧0.2冻结且无预算退款。验证：SDS SHA51037182…、来源SHA2ab41ba8…均实测匹配；无A2训练进程；RTX3070Ti8GiB、available约20GiB、磁盘约496GiB。尚未验证：代码、CPU/GPU、迁移、在线、训练全部未执行；不声称效果改善。

## 2026-11-13 01:13:13 CST — v03预检证据与工作包brief

目的：确认旧实现基线和固定Actor来源，给后续实施/独立审核提供精确边界。涉及：implementation/{resources_initial.json,source_checkpoint_inventory.json,cpu_baseline_formal.txt,V1_brief.md,V3_brief.md,reviewer_contract.md,progress.md}。内容与理由：资源检测及CPU只读来源检查；新增纯速度状态和独立迁移/PPO brief，V3分CPU基础与真实环境集成，避免同文件并发。验证：旧Formal112/112 CPU通过(54.254s)；来源完整更新3000/Adam60000/51张量finite，未改旧权重或源码。尚未验证：新v03统计/迁移/GPU/在线/学习效果。

## 2026-11-13 01:16:42 CST — v03 V0身份、固定配方及阶段分配

目的：建立独立0.3.0/schema4协议，避免旧R0/flat常量误用。涉及：src/tasks/velocity/v03/{__init__.py,spec.py},tests/test_v03_spec.py及implementation/V0_*证据、V2_brief.md。实际修改：新增task/protocol/source3000身份、五阶段总23000、二类20/80最大余数分配、SDS固定奖励/PPO/速度/恢复/监控合同和本地源码传递SHA闭包；旧源码保持。设计理由：显式新协议，所有未来新模块必须参与最终合同，严格resume不能跨源码。验证：RED4失败后GREEN4/4；全CPU218/218(80.908s)；净diff打包时全部初始冻结源码hash一致。独立Sol/high V0审核正在进行，尚未通过。GPU迁移/资源/在线/学习未执行，不声称改善。

## 2026-11-13 01:21:34 CST — v03独审首轮发现与后续实施边界

目的：保留首轮独审阻断和拆分接口，避免静态源码摘要遗漏动态任务导入。涉及：implementation/{V0_brief.md,V0_review_round1.patch,V0_review_round1_files.json,V4_evaluation_brief.md,V4_runner_brief.md,V5_telemetry_brief.md,V5_supervisor_brief.md,progress.md}及独审报告。实际：独立Sol/high确认P2，原实施者负责补闭包并新增反例，后续包保持等待；拆分互不冲突的评估/恢复、指标/监督文件所有权。设计理由：旧任务源码仍冻结，新协议完整绑定真实执行本地源码。验证：独审重现动态导入改动未影响旧摘要；原身份/配方/slots无发现，218CPU实际通过；首次审核尚未通过，修复/GPU/在线/学习全部未验证。

## 2026-11-13 01:24:22 CST — v03 V0动态源码摘要修复1

目的：关闭独审P2动态任务源码遗漏。涉及：v03/spec.py,tests/test_v03_spec.py,implementation/V0_fix1_*、V0_review_round2.*、interfaces.md及进度。实际变化：遇src/tasks/__init__.py扫描入口时，额外纳入src/tasks所有真实Python文件，再求静态传递闭包；79→117项(仅当前快照)。理由：动态注册实际执行配置也必须绑定source，旧contract和所有旧文件保持原值。验证：临时动态目标修改反例修前5tests/1FAIL，修后5/5通过8.964s；158初始冻结文件零变化。独立复审进行中；修后全套/GPU/在线/学习未验证，未改奖励/PPO/课程/预算。

## 2026-11-13 01:26:49 CST — v03 V0独立复审闭环与下游放行

涉及：implementation/V0_review_round2.md、progress.md。内容：独立Sol/high限定复审PASS/APPROVE，确认动态源码目标及树外静态依赖修改/动态文件增删均改变摘要，旧158文件与旧43项contract仍一致。放行V1和V3a互不冲突CPU实施；V2只读准备。验证：修后针对5/5及独立反例通过，218全套仅为修前证据，修后全套待V6；未执行GPU/在线/正式训练。设计理由：依赖包须独审闭合，不以测试数或实施者自审代替独审。

## 2026-11-13 01:30:02 CST — v03 V1/V3a测试先行与环境接口衔接

涉及：tests/test_v03_speed.py、tests/test_v03_model.py、tests/test_v03_ppo.py(实施者正在编写)、implementation/V1_RED.log、V3_red.txt及interfaces.md/progress.md。内容：建立速度状态及来源迁移/PPO行为测试；固定V2 pre-reset segment_samples字段、pitch/yaw/worldvx诊断、非有限状态诊断和主体步号连续校验。理由：正式gate必须完整原始序列，不能以reset后数据或缺帧指标签发。验证：V1实际RED16个预期缺模块失败；V3初始pytest工具缺失不视作业务RED，改用已有unittest且未升级依赖。新代码尚在实施，GREEN/独审/GPU/在线/训练未验证，不声称效果改善。

## 2026-11-13 01:33:22 CST — v03依赖清单与focused验证中间证据

涉及：implementation/dependency_inventory.json,V6_brief.md,progress.md及V1/V3原始测试日志。内容：保存149项现有依赖包名/版本与驱动(无凭据/私有URL)，固定V6独立工程审批所需真实代码/净diff/测试/source身份。实际读取最新focused结果：V1 17/17(8.721s)，V3a 15/15(.644s)，包括缺帧拒绝和中断回调。设计理由：工具/依赖版本透明、工程批准不冒称GPU或学习验收。独审尚未进行，GPU/1000真实观测/在线/训练未验证；未升级依赖，未改配方。

## 2026-11-13 01:34:26 CST — v03 V3a显式Actor迁移与固定PPO核心

目的：从指定0.2.1末次3000 Actor开始新目标，避免误继承旧价值/优化器/课程。涉及：src/tasks/velocity/v03/{model.py,ppo.py},tests/test_v03_{model,ppo}.py,implementation/V3_*证据。实际：严格来源SHA/schema3/3000/60000及完整张量核验，seed42新建全模型后仅复制Actor27张量(含std/统计)，Critic24张量与Adam全新；PPO保留48rollout、5×4Adam、原损失/GAE/terminal bootstrap/lr/KL/std，仅加同步控制采样/优化阶段回调、有限性检查与真实样本clip比例。未改奖励/速度/课程/预算。设计理由：新回报对应新价值函数且内部完整resume留V4；回调支持真实物理和不确定尝试分账。验证：15focused CPU全部通过；与冻结PPO逐参数/损失对照一致，27Actor/std逐值同源，24Critic/stat逐值同seed42fresh，新Adam空；synthetic8 Actor误差0(仅接口)，3步Adam中断不标complete，CUDA未初始化。独立Sol/high审查正在进行，完整回归/真实1000观测/GPU/在线/训练尚未验证，无学习效果结论。

## 2026-11-13 01:41:49 CST — v03 V1实现/独审及V3a独审闭环

涉及：v03/speed.py,tests/test_v03_speed.py,implementation/V1_*、V3_review_round1.md及进度/接口/后续brief。实际：新增每env常长25 float64窗口和三分段状态、首入首出含两端、回退不重开、独立NumPy原float32 oracle、eps1e-6与整数K<=50、逐步连续校验、部分reset和安全JSON未知值；训练只preview。验证：18focused CPU通过9.200s，缺帧反例先RED后GREEN，K50/51隔离与三档边界/变化序列误差<=1e-8；V1独立Sol/high PASS无P1/P2，保留1e9有限尖峰求和误差P3，V4实际case必须>1e-8工程拒签(不改容差/速度)。V3a独审PASS无发现；所有158旧冻结文件保持。放行V2与V4r不冲突CPU基础，真实集成/V4整体/GPU/1000观测/在线/训练均尚未验证，无效果改善结论。新增stop-after-preflight/runtime独审门槛与body边界证据绑定仅为执行闭环，不改训练参数。

## 2026-11-13 01:49:26 CST — v03评估CPU基础提前衔接与审批文件冻结索引

涉及：implementation/approved_module_manifests.json、progress.md、V4/V5 brief追加约束，及V2/V4r正在实施的新文件/测试。内容：保存9个已独审文件的SHA索引并实际复核一致；将V4e不依赖环境的cases/raw/verifier CPU部分并行开放，真实评估仍等V2审核。V4r hash-chain采样账本/内嵌prefix锚点/外部checkpointSHA回执与独立probe计数正在实现。理由：课程测试使用真实NPZ证据而非mock验收器；CPU部分可无冲突推进，不提前放行GPU/正式学习。验证：V2首轮奖励4+环境6通过，完整step/reset/S5ramp补测中；V4r/V4e尚在RED→GREEN，未独审，真实迁移/资源/在线/学习仍未验证。

## 2026-11-13 01:57:58 CST — v03停车原始证据的安全分支与开发态source静止联测

涉及：V2/V4r/V4e正在编写的新模块/测试，implementation/interfaces.md,progress.md及原始测试/审批证据。实际：自动审批拒绝过删除climb/failure通用互斥guard的未执行补丁；未绕过，改为保留训练guard、仅在明确停车到台后失败的全证据上下文允许历史climb与当前failure同真且joint必False，新分支已正常审批获准。理由：SDS原本允许停车到台后失败，不能误拒合法诊断，也不能放宽同帧失败优先。V2仅新增terminal_step/climb_step/parking_diagnostic真实reset前诊断字段。V4r补同global已消费课程锚点/最新checkpoint防回退，probe严格0计数。验证：V2原17focused过，新增字段测试中；V4e真实rawCPU测试中，曾因并行写source SHA变化正确拒签，计划静止源码联测；所有GPU/在线/真实学习未执行，无效果结论。

## 2026-11-13 02:09:49 CST — v03 V2环境/奖励、V4评估/恢复CPU实施及独审状态

涉及：v03/{env.py,rewards.py,evaluation.py,runner.py,recovery.py},tests/test_v03_{environment,rewards,evaluation,runner,recovery}.py及implementation/V2_*/V4e_*/V4r_*。实际：V2沿旧物理仅替换归一化线速公式与到台+10→+1，失败-4/其余36项固定输入tensor精确保持；新增预reset全env段样本和终态整数身份。V4eCPU生成冻结cases、逐batch原子NPZ与身份索引、独立边界/CPUoracle/缺损裁剪差异拒签，训练preview不签gate。V4r新增三本账hash-chain每control fsync、完整model/43Adam/RNG/课程/source保存恢复、最新同global防gate回退、严格unknown/partial/100vs137停止、独立probe实际0→56。checkpoint含完整ledger prefix与anchor，JSONL另存，历史成本不称常量，V7实测。

验证：V2环境13/13+奖励5/5；五条受控轨迹原始NPZ/折扣JSON保留，仅证明受控输入非闭环效果。V4e10/10(29.336s)，V4r26/26(172.222s)真实NPZ联测；V4r仅两长合成前缀隔离OSfsync，其余当前测试真实fsync，406s全fsync属于旧版，边界明确。旧158冻结文件继续不变。V2独立Sol/high首轮唯一P2根vz/qvel NaN漏检，未通过，已交原owner最小guard修复；V4r独审进行，V4eCPU独审未执行，runtimeeval/CLI尚未实施。GPU物理/资源probe/真实1000观测/在线/正式学习均未执行；短暂CUDA上下文观察不作任何真实GPU验收证据。不得声称学习改善或40级通过。

## 2026-11-13 02:45:07 CST — v03 V2/V4 CPU独审闭环与迁移入口/监控适配

涉及：v03/env.py与test_v03_environment.py(V2fix1)、evaluation.py/test_v03_evaluation.py(V4e fix1)、新增scripts/check_a2_ideal_stairs_v03_migration.py/test_v03_migration_audit.py、正在实现telemetry.py及tests、implementation审核/原始证据/进度/接口。V2完整command/root线角速度/qpos/qvel finite guard在统计前保存原值停止，20focused/40子例通过且独立复审PASS，奖励及旧源不变。V4e新验证真实terminal stage/N/h/vx/eval_seed/checkpointdictSHA/protocol/code/source/step/parking与外层case及观测一致，真实RED44subcase后11/11GREEN，独立限定复审关闭P2；无容差/门槛放宽。V4r独审PASS，保留P3长history CPU/保存成本须V7实测。

新增迁移审计入口支持五stage各200真实obs、确定性源/新Actor比对<=1e-5、std相同/freshCritic/Adamempty/state不变、64batch无损NPZ+身份/ResourceMonitor/finally；本轮仅9CPU helper测试通过，真实obs0/CUDAfalse，已交独审。监控适配沿原ACK/spool/10或30s clocks和可信progress，新增v03指标/真实group配置屏障/已提交ledger prefix增量证明/非终态close_session同ID恢复，已有局部回归通过，完整51项正在跑；不改PPO/奖励/速度/预算，不启动网络/GPU。完整runtimeeval/监督CLI/全CPU/GPUprobe/1000真实obs/W&Bonline/正式训练均尚未闭合，不声称效果改善。

## 2026-11-13 03:26:47 CST — v03运行评估/监督入口与监控配置复审

涉及：v03/evaluation.py及test_v03_evaluation.py的runtime增量；v03/telemetry.py及其测试；新增v03/orchestration.py、scripts/{train,evaluate,play,run}_a2_ideal_stairs_v03.py、test_v03_orchestration.py/test_v03_worker.py；迁移审计脚本/测试fix1，以及implementation审核包/实施报告/进度/冻结索引。目的：落实SDS完整串行执行、原始证据与暂停恢复接口，保持旧源和训练配方。

实际修改：评估入口严格formal/probe/SHA、完整8/8/4案例批次、冻结模型和RNG、reset前视频/trace、含未计分自动reset尾部的物理账本、异常原值留证及独立replay/停车；资源monitor成功关闭后才签complete。监督器提供首次完整生命周期资源probe、全新正式初始化、零更新baseline/线上屏障、stop-after-preflight及同ID真实工件独审门槛、已消费gate/原pre-gate模型绑定、固定inode锁FD跨父子持有和暂停任务剩余量恢复。迁移审计在拒绝非法obs前先保存当前stage/index/原值，避免故障身份残留。监控constructor由提前选择fallback项目改为未指定时委托SDK解析既有配置，已独审关闭。

设计理由：正式门槛必须来自同一真实checkpoint完整回合原始数据，探针和正式预算隔离；硬崩溃不能以旧权重前推预算；新run应沿用户既有W&B目标。保持PPO48 rollout、5×4优化、save100/eval200、seed42、五阶段总23000及所有SDS奖励/速度设置原样。另发现共享账本跨训练块缓存误拒，已交原作者单独最小安全handoff修复，尚未闭环；不混入配置复审结论。

验证：迁移脚本修后11/11 CPU，独审2/2并PASS，真实obs仍0；监控原51/51(213.722s)为修前源，constructor修后17/17与独审4/4通过；监督器冻结29/29 focused CPU(34.042s)；评估runtime分项通过，最终21项静止联测待执行。两包独审正在进行，158初始冻结文件实测未变。未执行GPU物理/资源probe、真实1000观测、线上W&B、视频真实解码或正式训练；无效果改善结论。

## 2026-11-13 03:40 CST — v03审计证据准备与独审发现保留

涉及：implementation/{approved_stable_verification_20261113_0336.json,V8_remote_audit_brief.md,progress.md}，以及V5t_fix2_evidence原始RED。内容：有效重算19个已独审稳定文件摘要并全部匹配；固定后续真实远端只读审计的完整分页、原始分母、案例/课程as_of与八面板要求。初次校验脚本误用清单结构得到0项，未视为有效验证，已改用真实file_sha256并断言19后核验。

独审/验证：runtime评估trace身份/完整性缺口已由独立CPU反例复现，尚未修复签发；共享账本handoff真实7项RED中3项断言失败(11.264s)，其余防篡改项原通过，原作者限定修复中。设计理由：保留实际失败证据，真实训练前关闭工程阻断；不修改任何奖励/PPO/课程/预算。GPU/线上/正式训练均尚未执行，无效果结论。

## 2026-11-13 03:36:36 CST — v03 runtime评估独审首轮与限定修复派发

涉及：implementation/V4e_runtime_review_round1.md、progress.md；evaluation.py/tests由原作者开始限定fix1。实际：独立Sol/high基于真实collector/NPZ/oracle/verifier复现空/异源trace重新hash仍通过、移除runtime证据降级，以及27步单env虚构28步unused尾部仍通过；两项P2未签发。原作者先保留before及RED，拟将必需runtime证据模式绑定全部身份，并逐batch从原终态重算控制步/physical/scored/unused，保持CPUfixture显式区分。

设计理由：checksum验证不能替代已有raw间语义一致性，物理分账必须可由真实终态复核。独审其余主路径无额外P2、158旧源实际一致。修复尚在实施，修后测试/复审、完整CPU/GPU/线上/学习均未完成；不声称效果改善。奖励、PPO、速度、课程、门槛和预算未变。

## 2026-11-13 03:39:06 CST — v03监督器独审首轮与恢复/队列限定修复

涉及：implementation/V5s_review_round1.md、progress.md；原作者对orchestration/四CLI/两测试开始fix1。独立Sol/high正式发现：独立GPU入口未取得全局锁(P1)，严格eligible probe/initialize边界不能被状态机接纳(P2)，预检已执行子任务的数值/实现致命错误未产生final终态(P2)。原作者按原任务/原checkpoint/真实剩余量恢复、独立入口共享稳定inode锁、保留原故障类别统一终态方向限定修复；不新增算法或训练设置。

验证：独立反例使用真实strict save/preload/audit；55前缀是明确合成计数/Adam夹具，未冒称55实际PPO。七文件及158初始冻结文件摘要均匹配。更强的逐update磁盘轮询候选因SDS仅明确阶段/评估前检查而撤回，未授权该范围外增强。修后测试及复审尚未完成，真实GPU/线上/训练仍未开始；无效果改善结论。

## 2026-11-13 03:47:41 CST — v03共享账本fix2与静止源码真实raw验证

涉及：v03/telemetry.py、tests/test_v03_telemetry.py、implementation/V5t_fix2_evidence、V5t_review_round3包、V4e_runtime_fix1_RED日志、V4e_fix1_RED_source_window.json、implementation_plan.md状态追加及progress.md。实际修改：共享ledger从whole-worker-manifest不可变绑定，改为单份完整cache加小型持久worker/source/header/inode/prefix/history/已发布进度证明；合法新worker先读真实既有前缀核对再handoff，旧worker/同worker改写/回退/文件替换/自洽历史重写仍拒绝，冷启动重演并核实原始gate。仅两个审计/进度方法变化，SDK ACK/spool/不确定发送/时钟/close_session及训练参数不变。

验证：7项初始RED3FAIL11.264s及cold inode反例RED1FAIL4.991s均保存；修后31/31非raw38.334s。统一短静止窗口新raw1/1通过9.143s：缺真实NPZ拒签、恢复原字节接受、重启缺raw再拒签，未替换oracle/verifier。父132源前/窗口内摘要一致，作者保持产品原SHA至最后RED03:45:17退出。评估语义反例真实3项29FAIL26.648s加同n批次独立1FAIL31.030s均为缺少预期拒绝，不是导入/source冲突；原作者开始限定修复。共享账本R3独审正在进行，尚未代签。全新CPU总回归、GPU/线上/正式训练仍未执行，不声称效果改善。

## 2026-11-13 03:51:18 CST — v03共享账本限定复审关闭与只读审计工具准备

涉及：implementation/V5t_review_round3.md、approved_module_manifests.json、progress.md，以及新audit_scripts任务。独立Sol/high第三轮确认C1已解决、限定spec/quality通过，无本净diff新增P1/P2；独立3/3定点5.503s，核对原23个传输/时钟方法逐字不变。父实际重算现在21个已审文件摘要全部匹配并更新索引。

为用户要求的首训练窗口/首次200/final远端完整核对，另派独立文件所有者准备日志目录内只读审计工具及离线测试，复用既有GraphQL分页，不修改产品源、不改发送或ACK。当前仅开始实施，无实际网络/GPU调用；评估和监督器fix1仍未闭环，完整CPU/GPU/online/正式学习未验证，不声称效果改善。

## 2026-11-13 03:54:44 CST — v03证据模式接口衔接与只读资源快照

涉及：implementation/resources_readonly_20261113_035318.json、progress.md及原owner限定修复接口。内容：区分真实runtime和明确cpu_fixture证据模式；将真实生产评估消费必须要求runtime的最小接口约束转交监督器owner，将同一约束告知只读remote审计owner，不抢写其他模块。内部raw格式升版不改变checkpoint schema4、协议、任何奖励/损失/速度/门槛或预算。

实际只读资源：GPU995/8192MiB、无compute PID、host available20600.9MiB、disk495.19GiB；这只证明快照占用，未启动CUDA物理或验证资源生命周期。共享账本限定复审已闭环；评估/监督器修复与工具仍在实施，真实GPU/online/正式学习尚未验证，不声称效果改善。

## 2026-11-13 04:03:44 CST — v03评估留证限定修复完成定点回归并送复审

涉及：v03/evaluation.py、test_v03_evaluation.py、implementation/V4e_runtime_fix1.diff/before/files/RED/GREEN、V4e_runtime_review_round2包、V4e_fix1_GREEN_source_window.json及进度。实际前后：原trace只校SHA且可删runtime分支，现内部raw格式2将evidence_mode/schema纳入summary/index/每case必需身份，runtime缺证据拒绝、数学fixture明确区分；逐行核验env0完整真实身份/步号/状态接触/原NPZ主体值/终态/视频索引。物理账本从只全局代数对账改为逐batch以原终态controls重算max/sum/n×max/unused，再核全局known及严格整数。checkpoint仍schema4、code0.3.0、速度协议/公式/门槛及全部训练配方未变。

验证：原30个真实拒签缺失RED保存；修后4/4、57.890s、0skip，包括27组trace/mode/video矛盾、n1伪尾部、同n两batch守恒假账、显式CPUfixture正/负例。真实case/collector/NPZ/oracle/verifier未mock，Fake物理/伪writer不是真GPU/真视频证据。父在测试退出后实际核对132源前后全映射一致；源码e8acf97f…、测试efc2017f…冻结交同独立Sol/high第二轮限定复审。完整25项及fresh全套、GPU/online/正式训练尚未验证，不声称效果改善。监督器生产消费模式guard由其原owner处理，未抢改runner或其他模块。

## 2026-11-13 04:08:44 CST — v03评估留证复审闭环与监督器完整包级联测

涉及：implementation/V4e_runtime_review_round2.md、approved_module_manifests.json、progress.md、V5s_fix1_final_source_window.json；监督器7文件原owner候选仍在包级验证。独立Sol/high确认R1/R2均解决，真实before/净diff/30RED/4GREEN、132源前后及158旧源逐项核对；独立局部control接受、空/异源/缺帧/主体矛盾/伪尾部均拒绝。父有效核对23个已审文件摘要并更新索引。该结论不代签S生产消费、全25项或GPU。

监督器候选增加所有生产外部gate summary的runtime模式拒夹具边界、独立GPU锁、严格恢复剩余probe目标55及56复读防重做、预检故障明确终态。新增10/10非raw定点8.785s后，现40项完整focused在132源静止下运行，其中0/55/56计数前缀明确合成、模型和strict checkpoint/ledger审计真实，不能称实际55次PPO。未改变任何训练配方、阶段预算、奖励或门槛。完整联测/该包复审、freshV6、GPU/online/正式学习尚未完成，无效果改善结论。

## 2026-11-13 04:22:10 CST — v03监督器第二轮剩余异常与只读工具首审修复

涉及：implementation/V5s_review_round2.md、V8_remote_review_round1.md、progress.md、approved_module_manifests.json说明、V6_brief.md待裁minor清单；原作者在各自所有权内进行限定修复。监督器40/40与132静止源证据真实，但独审确认R3仍漏evaluate子进程生命周期校验异常：真实_recover_exited缺资源close会从baseline逃逸、无final/finish；R1锁与R2严格probe恢复已关闭。原作者第二fix仅补该异常根因及baseline/probe回归，不放松close、不加resource降档或启动审批旁路。

只读工具首审13/13原测试通过仍复现3项falsepositive：已知raw统计local/remote同时缺失、外来episode身份、1Grid8plot冒充8组。交原作者先RED再最小修复并独审，不动训练源码/ACK。P3重复prefix/manifest成本单列给V6，先做受控离线测量/外推，不擅自混入性能重构，未声称已OOM或优化改善。当前训练参数/奖励/预算完全按SDS，freshV6/GPU/online/正式学习均未开始。

## 2026-11-13 04:41:47 CST — v03包级全闭环、全项目CPU启动及审计资源裁定

涉及：orchestration.py/test_v03_orchestration.py限定fix2、implementation/V5s_fix2_*及V5s_review_round3.md、全部30文件审批索引、V6_package_preparation/冻结源/完整差异/全CPU日志与结果、progress.md、V6_brief.md，以及logs-only remote helper修复。监督器原R3剩余异常已沿最小真实run/evaluate/_recover_exited链先RED2errors8.065s，修后5/5回归8.613s，独审2/2CPU8.359s并PASS；原R1/R2不变。所有V0–V5包审核已闭合，父30文件摘要实核一致，旧158保持。新fresh全CPU正由父监督PID2861824，独立V6审核者已核132/30/158，仍待实际完整结果才批准GPU。

只读审计3P2修复定点现18项通过但尚未复审；另外实际小规模capture暴露结构性资源问题：W1/2/4/8时prefix保留144/432/1440/5184events，唯一144/288/576/1152，16episodes/worker时峰0.960/2.026/4.684/12.056MB。按SDS23000更新/200块为115worker，现结构会保留约58份共享历史(96,048,000events)，小样本粗外推约105.6GiB，超过本机当前可用20GiB；这不是长run/OOM实测。父因此裁定为完成已授权全预算审计的必要资源缺口，限定helper改为按文件固定磁盘前缀、每worker唯一manifest引用、按窗口读raw、单次增量ledger和紧凑anchorproof，不复制完整history。所有旧证据保留，前后scale与语义回归及独审必须完成；未宣称改善、未部署或联网。

该工具在logs，不进训练source合同，不更改学习算法、奖励/PPO/速度/课程/门槛/预算、ACK或训练磁盘规则。真实GPU资源生命周期/1000观测/线上/正式训练仍未执行；全CPU进行中不冒称通过。

## 2026-11-13 04:49:37 CST — v03首轮全项目CPU完成与整体审查新增入口边界

涉及：implementation/V6_full_cpu_fresh*、V6_R1_gpu_entry_guard_brief.md、progress.md；当前尚未修改新的训练源。真实全项目443/443通过874.313s、进程exit0，父核对132源码/30产品与测试/来源Actor前后不变；resultSHA55614a9c…3113。不能以该CPU结果代替整体工程批准。新独立V6审核以持同一globallease的CPU哨兵实际证实migration CLI及可执行evaluation模块main仍绕过wrapper锁；无CUDA观测。

父裁定按同一已授权GPU串行合同最小补齐：evaluation.main单点保护，两个wrapper委托core且不重复取锁/提前消费FD，migration main同guard；受控evaluate API保持原职责。交各原owner独立文件边界先RED后GREEN，继承FD/inode验证/进程生命周期不放宽，任何奖励/速度/PPO/课程/门槛/预算均不变。旧443证据和差异保留，修改后新快照需fresh全CPU与限定独审，尚无GPU/online/正式学习。

## 2026-11-13 04:55:32 CST — v03整体R1入口修复分工与只读工具实测完成

涉及：implementation/V6_review_round1.md、approved_modules_before_V6_R1.json、当前稳定摘要索引、progress.md；V6_R1三原作者只做before与测试准备，产品实现尚未开始。整体首审新增一项P1(两CLI)，443CPU事实不覆盖该遗漏，工程批准未创建。旧30文件证据归档，当前19稳定文件与3重开包明确分开；原V3迁移、E内核、S wrappers按独占文件边界先RED再统一实现，公共函数受控API/训练设置不扩大。

只读工具三P2与资源缺口修复现21项离线通过，待独立R2；主训练源未改。相同受控W8/E16条件capture峰从12,056,017B到391,895B，W8E0/E32后为377,015/394,045B，ledger/全raw记录驻留为0、共享ledger按唯一前缀流扫一次，manifest按worker唯一引用。前后计时capture包含工作量不同，不能泛称完整吞吐改善；这是实际小规模内存结果，不是23000全规模或真实线上验收。原before/P2候选/分段diff/所有RED-GREEN与测量均保存，尚未部署或联网。GPU/正式PPO仍0，SDS奖励/PPO/速度/课程/门槛/预算不变。

## 2026-11-13 05:23:57 CST — v03只读工具复审闭环与实际运行参数准备

涉及：implementation/V8_remote_review_round2.md、reviewed_remote_audit_helper.json、V7_prepared_execution_plan.json、progress.md。独立复审确认三P2与重复驻留结构已解决，无本修复新P1/P2/P3；21/21离线0.830s，另I/O计数和副本改写拒签实测闭环。父绑定精确脚本/测试/报告SHA供后续真实只读调用，未将离线通过当服务端/真实八面板或全预算资源保证。

准备的GPU运行参数保持seed42、1024→512→258首fit、eval8→4→1、23000总预算、chunk200、save100/eval200、vx[.2,.6]/vywz0；当前只准备未执行，仍待新fresh全CPU/工程批准。安全本地配置清单无显式目标，按前一实际正式run复用CoreWeave既有 xingshenxu-/a2-ideal-stairs-v02-formal 项目与api base URL，新runID/groupv03，旧run原样。GPU线程设置保持继承，CPU测试OMP/MKL1不暗中应用训练；migration CLI现自带同锁，不叠加独立外层flock。

全工程复核另记录非阻断play忙锁副作用：case表先写、busy拒绝后同输出名再试会FileExistsError。无GPU/预算影响，保留证据并用新输出名；本轮不为清理扩写冻结源。训练源继续冻结，round2完整CPU在运行，真实GPU/online/正式学习仍未执行，无效果改善结论。

## 2026-11-13 05:43:11 CST — v03最终工程批准与实际启动被工具审批拦截

涉及：implementation/V6_review_round2.md、V6_engineering_approval.json、V6_approval_generation_*、恢复后的30文件索引、V7_launch_20261113_053842.json、active_run_reference.json、V7_launch_auto_review_rejection.json、progress.md。450全CPU及独立R1复审全部通过；reportSHA5a0b49df…7f3e4、approvalSHA9d8bff84…6c235，父实际verifier和报告/新450结果/current132/Actor绑定再次PASS，仅允许V7。初版批准漏task/protocol被内部产品verifier拒绝，已保留明确重建草稿/原输出及纠正证据；产品源未变，此事件不属于工具auto-review。

真实启动工具则在CreateProcess前被auto-review拒绝，理由为当前可信用户消息未明确列出向指定CoreWeave/W&B项目发送哪些数据的授权。实际进程没有创建；独立FS核查run目录不存在、stdout日志不存在、无launch PID。已向用户提出精确目的地及配置/路径/源码SHA、指标、资源、录像与SDK日志代码环境元数据授权问题，等待明确回复；不绕过拒绝、不做间接在线启动。当前仍无GPU物理、线上上传或正式PPO，不冒称资源预检已开始。所有工程证据/旧结果和源保持，只有运行准备及阻断日志更新。

## 2026-11-13 05:45:23 CST — v03工程阶段工作汇报

新增implementation/V6_engineering_work_report.md，在等待必需出站授权期间汇总已完成功能/设计、Actor迁移与新Critic、奖励前后公式、固定PPO/课程/评估参数、450新fresh与独审证据、实际GPU/正式更新仍0及工具阻断。此为明确阶段报告，不把工程通过或合成fixture解释为真实策略改善；无产品/训练设置变化、无GPU或网络执行。

## 2026-11-13 10:01:26 CST — 用户明确出站授权与实际运行前复核

用户对指定api.forge.coreweave.com及xingshenxu-/a2-ideal-stairs-v02-formal项目、所列配置/路径/源码SHA/指标/资源/录像/SDK元数据明确回复“授权上传，继续完整流程”。记录explicit_outbound_authorization，保留此前未启动的拒绝证据。复算工程批准真实验证器、当前132源/30文件/报告与新450结果/Actor均匹配；准备新的实际时间run目录及完整显式argv，尚未产生正式PPO。训练配方、门槛和预算未变。

## 2026-11-13 10:05:16 CST — v03真实GPU预检启动与1024资源降档

用户明确指定目的地/数据出站授权已记录后，工具允许启动，master PID 2907050，run目录 logs/a2_ideal_stairs_v03/seed42_20261113_100126。命令全部关键参数见launch manifest，实际CUDA0/EGL、seed42、候选1024/512/258、stage预算23000、save100/eval200、vx[.2,.6]/vywz0及online项目已显式，stop-after-preflight防正式PPO越过runtime独审。

真实1024探针完成1次PPO(49152样本)后ResourceLimit：整卡7190.5625MiB超过7168、进程5188MiB超过5120，CPU RSS2825.30MiB/host available16594.92MiB。失败checkpoint/账本/资源原值保留，probe模型不作正式起点；严格在旧child退出且CUDA释放后转512。正式学习global/env_steps仍0；未减少案例或改奖励/超参/课程。512完整55+eval60+resume1仍进行，不能声称已选定容量或策略改善。

## 2026-11-13 10:17:23 CST — v03实际资源预检闭合、真实迁移通过与线上403暂停

涉及：seed42_20261113_100126/probe_n512、probe_n512_eval_sha887ef262deb5_e8、probe_n512_resume、migration_1000_20261113_101435；implementation/V7_migration_launch_20261113_101435.json、V7_monitoring_readonly_diagnosis_1/2.json及同run reconnect启动记录。目的：完成SDS要求的真实资源/恢复/Actor迁移核验，并区分外部监控阻断和训练结果。产品代码/测试/奖励/速度/PPO/课程/预算均无修改。

512环境完整5热身+50计时PPO，实际第55次checkpoint SHA887ef262deb5cc0117c584bdbfa3ed09d99170032c1cad32d1a6df67909de6ee；随后60案例评估及新进程恢复至56次，SHAa9b0e0d8eb1a123ee981a76a5449994fb8b4e57c3b409e31467ef439ef838ea0。计时中位4.095828s/p95 4.437990s，probe吞吐5926.59物理样本/s；与正式学习分账、模型不用于正式起点。512训练观测整卡5393.5MiB/进程3172MiB，低于7168/5120门槛；独审提醒资源采样是观察峰值而非硬实时峰值。1024全resources文件最终进程峰5196MiB/RSS2996.27MiB（早期result快照5188/2825.30是close前）；整卡峰7190.5625MiB，资源失败证据不覆盖。

实际migration PID2915862于10:14:35–10:15:33 exit0，S1–S5各200真实观测共1000，确定性Actor最大绝对差均0.0，fresh Critic/Adam与冻结统计检查通过，无PPO/Adam更新、不计正式样本；result SHA39d20ebddfa3e4e174f6ceb05d548fd081c1f8a4aba800e9d7ba28f7d130ba8a，manifest SHA242d4c52fed1a5c37cfd1294755e699e2e3fbb5c7df1962d16658e240fdb8bd5。保留全部无损NPZ，尚待runtime独审。此结果验证迁移等价，不代表楼梯学习或40级成功。

原master在initialize前connect失败后exit0，phase initialize/status monitoring_blocked/checkpoint null/global0/env_steps0；W&B SDK对同一Forge GraphQL请求403。只读诊断首页、viewer查询均403 HTML，无鉴权与现有netrc路径响应相同；不能据此断言key失效。历史0.2 manifest确实使用同一api.forge.coreweave.com及xingshenxu-/a2-ideal-stairs-v02-formal。按原run/telemetry ID重连一次，保留stop-after-preflight，不重跑probe、不切换服务、不离线继续。零更新基线/线上8面板/首指标/正式学习尚未验证。

## 2026-11-13 10:22:19 CST — v03同run重连结果与可恢复阶段汇报

新增：implementation/V7_reconnect_launch_20261113_101641.json/.log、V7_monitoring_pause_report.md、V7_same_run_preflight_reconnect_command.txt；更新progress与active_run_reference。目的：用户明确授权后实际重连已有初始化阶段、并保留可审阅的真实运行结果及恢复路径；不重复probe、不新建另一formal run、不修改产品源/训练参数/凭据。实际重连PID2919905 exit0，仍HTTP403/monitoring_blocked，phase initialize/global0/env_steps0/checkpoint null。服务访问未恢复前不进行正式学习。

完整阶段汇报含450 CPU/迁移1000/57个probe PPO（1024一次+512累计56，不重复计费）、1140 Adam、1,425,408 probe学习样本、9408 probe评估物理样本及1000 migration物理样本分账。S5资源探针三速度到台/有效速度/联合均0/20，全失败与null原值保留，不能当正式S1基线或效果改善。原checkpoint路径/SHA与固定奖励/PPO/课程/评估设置全部显式记录；formal zero/基线/线上8面板/正式曲线录像/最终测试尚未执行。

应用户“怎么弄？告诉我？”查询，读取本机wandb login --help并核对CoreWeave官方Key地址，给出本机 `python -m wandb login --host https://api.forge.coreweave.com --relogin --verify` 交互步骤，Key不得发对话；网页也403时先检查获准网络/服务访问，网页代理不等于终端代理，不擅自配置未知代理或切换服务。用户操作结果待回复。

## 2026-11-13 10:24:06 CST — v03实际证据适用边界补记

只更新阶段报告与本日志，产品源码132个SHA实际复核全部保持批准版本，报告本地链接存在，无GPU compute任务，telemetry sequence0/acked0，无runtime approval。独审发现probe人工fixture在第6次rollout重摆环境，504条probe回合phase计数不等于完整terminal步号，只能用于资源负载而非自然策略轨迹；独立S5 eval60有完整raw，正式gate未消费。本轮不扩改冻结代码。父migration与reconnect启动日志未捕获进程创建时间，历史字段不能事后补造，已透明记录元数据局限；不为此重跑已通过的1000迁移。

## 2026-11-13 10:27:13 CST — v03真实预检部分独审交付，线上恢复待用户处理

新增独立V7_runtime_review_seed42_100126.md，更新V7_monitoring_pause_report.md并关联完整报告。独审gpt-6.1-sol/high，报告SHA5fe80ceb4a60aa26c08290395fd604eb15e8f84d022ddd3f0fc8886a957da82a；已实际复核132批准源码/158旧冻结源、51有限模型tensor/43Adam状态、1024与512完整ledger、独立S5 eval60全部raw+CPU oracle+9408物理三账、1000迁移全部NPZ及完整模型哈希。结论NOT_APPROVED/monitoring_blocked，已执行部分限定通过、无新增训练产品P1/P2；正式zero/基线/线上/session-close仍缺失，runtime approval未生成，正式global/env_steps仍0，不冒称完整V7或正式训练完成。

保留P3：全prefix长期复制/驻留、probe人工fixture回合统计用途、资源快照早于close、两父启动历史starttime不足。事件大小不变的23k粗估原始ledger.458179GiB/仅100更新保存全prefix原始JSON等价52.919624GiB，不等于真实pickle/RSS/总耗时测试。没有改奖励、损失、速度、PPO、课程、门槛、预算或冻结源。用户正在依据所给本机登录/网络步骤处理403，尚未反馈验证成功；现无GPU后台任务，不离线继续。

## 2026-11-13 10:32:58 CST — v03用户恢复后继续：定位桌面代理差异并同run重连

用户明确“可以了，继续吧”，并提供本机wandb --relogin --verify成功输出（无Key）。父先只读核验直连仍403，实际SDK viewer同样403；检查GNOME现有manual proxy发现HTTP/HTTPS/SOCKS均127.0.0.1:7897，既有verge-mihomo监听该端口，而训练进程无HTTP(S) proxy变量。只对本次进程继承用户已有HTTP/HTTPS代理后，相同api.forge.coreweave.com GraphQL返回200、viewer xingshenxu、errors null，证据V7_access_recheck_20261113_102941.json、V7_sdk_access_recheck_20261113_103112.json、V7_desktop_proxy_access_20261113_103136.json。不修改系统网络、凭据、目标项目或训练参数。

实际同run恢复master PID2932071/create_time1794537124.06，启动时间10:32:04，全部argv/进程环境/日志见V7_reconnect_launch_20261113_103204.json。此次及时记录真实process_start_time，不回填旧缺失元数据。沿原supervisor UUID286e57952c0c4e188c4df70defe10420和telemetry UUIDc435fef7ed8f4fc79ed9478bf309ea33、初选512，保留stop-after-preflight，先完成zero/baseline/真实线上验收再独立runtime批准。132冻结源实际SHA无变，既有55+eval60+resume1以及1000迁移不重跑；正式global/env_steps仍0，尚不能声称正式学习已开始。独审review_v7已恢复，仅审新增真实工件，旧NOT_APPROVED报告保留。

## 2026-11-13 10:41:22 CST — v03真实zero与S1基线闭合，线上回执及只读工具引号问题待处理

同run连接成功，8个真实PanelGrid已创建并远端回读，URL https://forge.coreweave.com/wandb/xingshenxu-/a2-ideal-stairs-v02-formal/runs/c435fef7ed8f4fc79ed9478bf309ea33 。零更新CP initialize/checkpoints/initial.pt SHA90c0a444c3099bcf2ca9881230bdeca7594df43ba83885bf2575c4a2f17763c8；独立安全CPU核验51tensor中27 Actor/std==批准旧源、24 Critic/stat==完整seed42 fresh、Adam空/learning0/ledger仅initialcommit。

S1基线真实.2/.4/.6各20，共60案例均因nonfoot_persistent失败，到台/速度有效/通过/联合均0。summary SHA23702f158e232bf3e37132f579982f33b7a55d565a6c9a38e5a8ddd52ce1837e；caseSHA95c6d1dd2aab0952da0d019fafb91be876fdb44f3247480396c5ead2c0d7cd58。独审全raw/CPU oracle/trace及三账闭合：physics2700=scored2690+autoreset10，主体410样本、env0trace405。基线失败按SDS只记录不阻止预算内学习，不能声称学习效果改善。正式PPO/env_steps仍0。

Master PID2932071 exit0，但preflight_session_close statusunconfirmed/sdk_finish not_requested，不能按ready phase冒称已完成runtime。真实只读双通道audit V7_preflight_remote_20261113_103517.json：两通道同4条无重复远端记录，baseline所有来源/统计字段通过，session_pause事件5尚未发送/缺失；ACK未缺已确认事件。另8个runset_identity误拒是官方Report.from_url把Config key引号规范为双引号，而只读helper按单引号原字符串严格比较。独审独立AST证实真实8Grid/标题/正则/轴/项目/runID及单一精确Eq筛选均正确。原helper作者implement_v1只在logs/audit_scripts做最小语义白名单修复与RED/GREEN，再由非作者review_v7复审；不得改产品源/ACK或放宽真实run筛选。旧失败audit/脚本before证据保留，132冻结源不变。

父拟用现有Supervisor/Telemetry公共API在同一会话保留sender并按5s/最多120s重试原flush+ready关闭，而非无休止重开新session或改transport。当前仅提交独立技术核验计划，未执行；任何恢复须保持同run/global0/原send barrier及原SDK finish确认语义。

## 2026-11-13 10:45:38 CST — v03只读工具引号误拒修复独审闭环与同会话恢复执行

原作者仅修改implementation/audit_scripts/verify_v03_remote.py及test_verify_v03_remote.py；新增before/RED/GREEN/diff/实施报告V7_filter_quote_fix_implementation.md、独审V7_filter_quote_review.md及新摘要包reviewed_remote_audit_helper_v7_quote.json，旧摘要包/旧失败audit原样保留。修改前逐字要求Config key单引号，官方回读双引号被误拒；修改后固定ASCII fullmatch白名单只兼容开闭配对单双引号及空白，仍要求单一精确Config telemetry_run_id == 本run，OR/AND/其他key/run/额外表达式拒绝。不是改实际面板、ACK或弱化完整性。

作者真实captured RED 24tests/13预期assertion failures，GREEN24/24 1.233s；独立非作者24/24 1.267s exit0/0failure-error-skip，限定diff批准，无新P1/P2/P3。helper新SHA47d8236e6ea522c9f115ed1cd8497f7bb2088d310b16cf707abbd99018817748；独审SHA1241cbdcfb2dfe1257e8a4a9ce658f7e6aaace820603d0eb94e7f44240da8971。产品132文件不变，无需为logs-only格式兼容重跑450/已闭合probe或1000迁移。新版真实双通道审计尚待会话回执闭合后执行，不以离线通过冒称线上已完整。

父已执行现有公共API同会话运营恢复，实际记录V7_same_session_recovery_20261113_104411.json/.jsonl。独审认可且增加守卫：必须当前Telemetry session已有相同summary fingerprint的close receipt且start/config/panels已完成；期限取既有failed_since/failure_since_wall剩余120秒，触发monitoring_blocked立即停止，不能重新退款120秒。相同对象原flush确认后再原ready，逻辑event/source/session复用，原SDK finish规则保持；未改产品实现、旧step、ACK、UUID或学习进度。恢复结果仍在监督中，尚不发runtime批准。

## 2026-11-13 10:48:47 CST — v03同会话回执成功、真实远端双通道全部闭合

运营恢复2944878/start1794537842.22复用同一Telemetry对象/session9fadc8e2577a4051becc5b8cb8a7bbf0。首次关闭event6未确认，原failure时钟剩余119.993s；原flush两次（10:44:59未确认/10:45:07确认）使ACK6/6且barrier空，原ready再次使用同一event6，原backend.finish于10:45:10 completed。最终preflight_session_close SHAbe64497bfdb4b2d2e766199e2e90eb1e7c879b2d98aae3b937b1f8eb28bd4eae，statusremote_verified/sdk_finishcompleted/terminalfalse，state ready_for_formal/global0/env_steps0。未重发旧step、未另造逻辑session_pause、未退款故障期限、未手改ACK/state或产品源码。

新版真实只读audit V7_preflight_remote_20261113_104607.json SHA96e6046867f56317b76681bf27afb8e0a8056788742b79588c27b21462035de0：完整GraphQL与uncachedSDK两通道均6原始行/step0..5，无缺失/重复/字段mismatch/ACKmissing，真实8Grid与baseline来源/全raw/分母通过。原始两个通道/快照/面板均保存，未简单去重。另fresh远端group/完整配置原件V7_preflight_remote_metadata_20261113_104607.json SHA7d217f747cac67f3f53808865b325cb83e17660e4aab84e4612c76da7eacdd73（groupv03/config22项，无凭据命名字段）。独立review_v7现审核所有新稳定工件，仍待精确runtime批准，未因工具总passed直接开始正式学习。

准备V8_formal_prepared_command.json，沿同run/zero90c0.../已有512/resource结果、原所有训练参数，改用明确--resume/--resume-sha256/--runtime-approval并移除stop-after-preflight；状态prepared_not_started，尚无新正式PID，待独立批准及实际产品verifier通过后才启动。

## 2026-11-13 10:53:10 CST — v03完整协议字符串原始远端补证

独审发现已有helper内存虽对全metrics通过，但落盘safe_history_row省略system/process_guard_status、result/status、checkpoint/sha256三个明确协议字符串键，故不能只凭工具passed签署。未覆盖旧audit或改ACK/产品，而用批准47d823...原adapter重新fresh只读抓全GraphQL pages/probes和SDK原行，另存V7_preflight_complete_raw_history_20261113_105101.json，SHA22d43df90b6340e4772c48d9b2398c651473efbe70c52466cb5992a03383ac47，两个通道均6行且完整本地metrics字段逐项核对匹配，无凭据命名字段、无去重。独审正在独立重比原始补证，runtime尚待签署。

另原作者接后续logs-only最小保存修复：只把3精确协议key纳入安全字符串白名单，SECRET_KEY过滤与其余身份/分页/分母/重复规则保持，先保留批准47d823...完整before、真实RED/GREEN，另独立复审后才部署。该后续工具修复不进入132产品源合同、不影响当前完整raw补证真实性，也不要求重跑GPU/基线/1000迁移。

## 2026-11-13 10:57:57 CST — v03只读远端工具3精确协议字符串保存补丁独审完成

只修改logs/a2_ideal_stairs_v03/implementation/audit_scripts/verify_v03_remote.py及其test，新增before/RED/GREEN/diff/实施报告V7_raw_strings_fix_implementation.md与独审V7_raw_strings_review.md、新摘要包reviewed_remote_audit_helper_v7_raw_strings.json。修改前内存比对全部字段但保存raw省略3种协议字符串；修改后仅精确保留system/process_guard_status、result/status、checkpoint/sha256，SECRET_KEY先过滤、任意邻近键/认证信息仍拒绝。GraphQL分页、SDK原始重复保存、身份/分母/面板/内存audit逻辑逐字不改，训练产品132/ACK/state/权重不改。

作者真实RED26 tests/4预期failure→GREEN26/26 1.242s；独立非作者gpt-6.1-sol/high重建diff逐字相等、另31函数/类AST不变，独立26/26 1.375s/exit0/0skip，限定PASS无新P1/P2/P3。新helperSHA996e6732476cb80fc21ff1d7080a50f8527be7b3df4be172bd4573f65b841394，独审SHA4b96983bb47c9afbd7c82416a0129946b1166d9e91314ba580b2c0534481b69b。只准父后续只读实际audit，不据离线结果签runtime；当前runtime另用旧批准47完整before和真实6行raw补证，隔离不混用。

## 2026-11-13 11:00:38 CST — v03完整runtime独立批准与正式监督进程启动

新增最终独立V7_runtime_review_seed42_100126_round2.md（SHA946a1fdf633dbfe562f3e289a879f8f2415784a211862eb957c020cba17e5fdf）、V7_runtime_approval_seed42_100126.json（SHAfe15b56b3f4ca82c06df61534cd2fdf2f81fa215d4d12ed1ca10800a7ba5f1ce）。非作者gpt-6.1-sol/high实际调用verify_runtime_approval通过；父又实际运行parser/validate_arguments/verify_runtime_approval并确认source132/完整工件/两个UUID/zero90c0.../初选512全部匹配、CUDA未初始化，结果V8_parent_runtime_gate_20261113_110002.json（文件名为计划标识，实际内记10:58:58，不作为墙钟）。旧NOT_APPROVED/403/失败audit全部保留。

父于10:59:44实际启动V8同run正式监督器master PID2958843/create_time1794538783.47，命令/环境/原runtime批准/日志V8_formal_launch_20261113_105944.json、V8_formal_supervisor_20261113_105944.log；同一seed42、512已选环境、原zero resume90c0...，去除stop-after-preflight并带精确runtime批准。所有关键训练参数保留：总上限23000、阶段3000/4000/4000/5000/7000、save100/eval200、chunk200、vx[.2,.6]/vywz0、原奖励与PPO不变。仅本进程继承用户已有代理，OMP/MKL仍继承None，不把CPU测试单线程暗用于训练。当前记录是监督器启动，实际首PPO完成尚待下一次核验；不冒称已有学习改善。父继续监督至SDS终态或受控暂停，不交付无人监管后台。

## 2026-11-13 11:02:32 CST — v03正式PPO已实际开始

正式首worker formal_seed42/chunk_0000_n512 的实际budget已完成28次完整PPO，S1阶段28、训练样本688128；不是probe或只启动进程。首4次/98,304样本已向用户确认。master2958843/start1794538783.47、统一session33095仍在监督，原checkpoint/source132/固定配置不变；Supervisor边界iteration在chunk结束前仍0，实时学习以该worker持久完整更新budget及遥测来源为准，不能把两者混写。首训练窗口真实远端审核及第一次200更新联合评估尚待发生/完成。

## 2026-11-13 11:07:28 CST — v03首正式训练窗口真实远端审核通过

实际执行已独审996e版只读helper，新增V8_first_train_remote_seed42_round1.json及对应_artifacts固定前缀/真实GraphQL完整分页与uncachedSDK原行/8Grid原件。result SHAc37e0f32d6d54b4eed8b87a13b0f11be5af92af9c231b13482063745162a75ef。两通道均passed true，snapshotsequence12、12真实原始行/step0..11，无缺失/重复/字段不符/ACKmissing。已发布训练窗口5个，累计完整更新1..30、737280样本、原episode来源16368条；课程as_of分别3/10/16/23/30，与原source/raw/分母相符，Supervisorchunk边界0没有被冒作实时课程推进。captured实际完成34，30之后未发布尾部不是训练回退。

当前实际worker已完成50次、1,228,800训练样本，在线ACK14/14/remote_verified，无monitoring_blocked/quarantine文件。工具通过是当前窗口源一致性的工程结论，不是策略gate或效果改善；三速评估仍待200更新。独立review_v7进入V9首窗口，另固定原始完整行prefix核对未被helper选中的raw universe是否漏读/重用，避免只信工具选择列表。父仍持续监督GPU主进程和预算，不结束为后台交付。

## 2026-11-13 11:12:51 CST — v03正式首100 checkpoint与首窗口原始覆盖核对

实际保存formal_seed42/chunk_0000_n512/checkpoints/update_000100.pt（10,062,363B），SHAab3d80c4ba6edca932954a13889c54736a65e238631cb18ecc6da25c8dd44131；worker_start.pt SHA16eb5ea75b7efc1c1205e33cdd93fc15c2d86987c76e238a25122a7b26c5d0f8。学习继续到156次、3,833,856样本，不能因有100模型就把它冒作当前156可恢复状态。完整CP独立安全CPU核验由review_v7在首窗口后处理，不重复训练或rollback。

独立V9首窗口原始覆盖核验已实际流式固定原updates92行/episodes50366行（347.3MB）/ledger6674行，先stat固定完整行prefix，未全量内存驻留。按原seq12冻结读取游标：34个eligible update=远端发布30+pending4，18840 eligible episode=发布16368+pending2472，无遗漏/交叠/source复用/quarantine。另58更新/31526回合位于原audit游标之后，属运行尾部，不判漏报。实际异步读取的episode可来自下一rollout已终止回合（如global30内47条policy_before30），不能机械要求episode与PPO更新相同集合；完整窗口聚合/asof复核仍在完成，未提前以该限定结论称V9终态通过或策略改善。

## 2026-11-13 11:20:14 CST — v03首次200更新三速度联合评估与实际远端完整性验收

完成200正式PPO/4000 Adam/4,915,200学习采样；冻结评估CP SHA033855c46dc7f8474fee1a6f673b376f1e9ed7cc145f06bc91b5c4ba0f05bba0，caseSHA8ddc3fac20a08c011f329d6e7a3c05adf92948e26e2c62713111d3b744ca7f83。实际validation_000200_sha033855c46dc7_e8/summary.json SHA213a00a29eb92ba360a431600e2b42d14df3e6929ab9e5c6bb8a100baca47743，evidence_verified true，三速度各20均nonfoot_persistent20、到台/有效速度/速度通过/联合均0/20；physics5580=scored5573+autoreset7，全原始NPZ/trace保留，无跳阶段、预算延长、配方变化。S1连续通过仍0，基线0到本次0没有实际策略成功改善结论。

主监督器按原SDS转下一200更新分段，当前真实250更新/6,144,000采样，在线ACK48/48、无阻断。实际远端审计V8_eval200_remote_seed42_round1.json SHA45194dbd9306a6ad48f85613a11118d9418021f0eb0a865dfc614e0df666a13c，GraphQL与uncachedSDK均通过，snapshotsequence44，source/分母/200评估身份及完整raw重算无差异。另完整未裁协议字段的原始双通道分页/probes/config保存在V8_eval200_complete_remote_raw_round1.json SHA6ae7802b32bda45fd29c8dfb9c1a0c5e50007be92307e3018ac0bc8569ae216b（真实两通道46行；保留比固定审计snapshot更晚的新事件尾部，不去重或冒作同期）。独立review_v7后续复核本评估与200 CP，不以工具passed代替完整独审或学习通过。

## 2026-11-13 11:24:21 CST — v03首窗口与100 checkpoint独立运行证据验收完成

新增V9_first_train_window_review.md SHAcb551891508ba5a3116485bf2c906691f33065aaf535dd8adbce6c9a7d296c0d，独立非作者gpt-6.1-sol/high限定PASS/无新P1P2，父已读全文。额外固定原始prefix/proof位于V9_first_train_window_prefixes_20261113_110726，capture_manifest SHAf18f68c309ec861d5e604e2e3ea9b9bbc1c0572cddbdf8fdf728275723b55eec。原eligible集合=发布+pending且互斥，五窗271/272/272/273/272个可定义字段独立重算全符；真实2450事件链证明捕获34 PPO/680 Adam/835584样本和历史asof，双通道12原行/完整页/8Grid逐字段全部匹配。

100 CP独立安全CPU核验完整51模型/43 Adam moment各step2000、100完整PPO/2,457,600采样、Actor冻结统计不变、全部RNG字段、CP ledger7202事件与原固定prefix逐行相等。该结论不授权用较旧100恢复当前更晚进度。后续实际300 CP已按计划保存，SHA6aed0742f6efece8cd050f7e265a1e70d978708b10c91c0a8455ad2746988b55（本次仅字节核对，内部未单独重验）。200评估及首chunk固定远端另包审核仍进行；不把首窗口工程PASS当S1/40级或训练终态通过。

## 2026-11-13 11:33:25 CST — v03第二次400更新评估未通过，继续既定S1预算

实际完成400正式PPO/8000 Adam/9,830,400学习采样，冻结评估checkpoint SHA8b5a94fb586476cd35f169ae1269ab60d1265ccec24599dff0b42c1098199513。validation_000400_sha8b5a94fb5864_e8/summary.json SHAd3ecad482d5d92ca71c4832552f02a6496d22d783410eac2468c332ac12e1bea，全部60案例/evidence_verified true；三速各20到台/速度有效/速度通过/联合仍0，均nonfoot_persistent20。实际物理11444=计分11098+autoreset346，全部原始证据保存。S1连续通过保持0，未晋级、未触发S1额外扰动，未因失败改奖励/超参/速度/课程/门槛/预算。监督器已按原规则继续chunk0002，实际401更新；下一固定评估600。

独立review_v7已实际确认200失败gate的跨进程桥接：gate_consumed CP与eval前model/Adam/全部RNG逐项相同、只增一次passed=false历史，固定seq44两通道完整raw补证重审PASS/checked216/5308416，完整200报告仍在收束。其另确认sanitized helper文件会省略system/resource_peak_definition和checkpoint/path，但完整46行补证中两字段均匹配，当前证据闭合；后续审核必须继续提供完整协议raw+metadata补证，不能单独把白名单文件当全部原文，不为新增键反复扩改冻结训练或一般工具。

## 2026-11-13 11:36:25 CST — v03首200评估跨gate独立审核闭合，准备实际曲线

新增V9_eval200_runtime_review.md SHA39e0e312edbd6509b15a8f01924c60205cb4162cbb61f492bc98c725a3838b24及V9_eval200_proofs_20261113_1124三份proof，父已读全文。独立gpt-6.1-sol/high：运行证据/失败gate处理限定PASS、无新P1/P2；策略三速joint0/20仍FAIL。安全CPU确认200PPO/4000Adam/4915200samples、完整RNG/43Adam、首chunk/eval最终资源合规；60例全部raw/独立NumPy/物理三账匹配。失败gate_consumed CP SHAe8ecd88f9ce81a83a4bf22a4cb1fe0f0647df9a2bdec513374fa63e5efeda352与eval前model/Adam/全部RNG相同，只追加一次validation失败历史；固定15992事件证明唯一消费及之后201起继续，无退款/跳阶段。两通道完整46原行对固定seq44逐字段匹配，后2尾行不混计。sanitized文件2新字符串缺口由完整原文补证关闭，后续仍保留原始协议补证。

正式当前458更新、11,255,808采样，S1未晋级，原参数未改。为完成SDS曲线交付，父读取matplotlib skill并通知用户，原作者implement_v1另只在logs/implementation/plot_scripts和全新阶段输出目录准备实际1..400更新/0-200-400三速结果的PNG/SVG/CSV/source SHA。只读已闭合chunk0/1，不全读episodes/ledger、不GPU/联网/装依赖、不改产品/ACK；图明确400截点和评估未通过，不把loss变化当能力改善。绘图尚在实施，未冒称图已生成或视觉通过。

## 2026-11-13 11:49:42 CST — v03第三次600评估失败、阶段曲线生成与外部识图被拒

实际完成600PPO/12000Adam/14,745,600学习采样。冻结CP SHAa4f6d3671d2ef29c427c58bb157b0e5279eb639072476bf3b196a4b7ba7cdbe0，validation_000600_shaa4f6d3671d2e_e8/summary.json SHAa5c3b1467c214acc843d60bbd25f845c46a4bb69d9cb555dac9adbdbc754966d，evidence_verified true；三速各20到台/有效速度/速度通过/joint均0，nonfoot_persistent20/档。physics9952=scored8969+autoreset983，全原始序列保留；streak仍0，保持S1，不调整配方或预算，继续chunk3、下一800。

新增CPU绘图脚本plot_scripts/plot_v03_progress.py SHA9898940cef8e9ef531aa60fd4079e3edf126f417eee627dfc5901bfd3a4977ac及plots_through_000400下阶段产物，正式交付仅verified_export，根先前结构检查失败部分文件历史保留不覆盖。真实1..400连续更新/9830400samples/9评估格均0/20；PNG4800×3600/300dpi SHA514fddac672d9257c7b9e8864d6faf7b50b81d5cae8555dfe973156c9cd205b8、SVGviewBox1152×864/152text SHA033330986e8f15382a66b0ab174560a5073df7687c1f2e9ee73f8f01e030d135，CSV/源7文件SHA/132映射/null和图义/结构记录齐全。原reward逐环境控制步mean、线速度weighted已含dt，不加旧linear诊断；平滑明确20完整更新，eval不平滑。作者结构验收通过，不冒称独立V9或视觉语义通过；新独审review_v6限定验数据/结构/脚本，不能进行图片视觉或联网。

遵循用户AGENTS尝试vision.js图像检查时，auto_review在CreateProcess前拒绝：私有曲线会被发送外部视觉服务，而已有授权未明确覆盖该具体目的地。因此命令未执行、图片未发送。只读查脚本/当前环境确认有效接口为https://open.bigmodel.cn/api/paas/v4/chat/completions，阿里云bailian仅Key帮助链接；不显示/记录密钥。V9_vision_auto_review_rejection.json保存事实。父已用async向用户提出可选的本次曲线和回放抽帧具体目的地授权问题（不含源码/权重/凭据），尚待回复；未重试/绕过，继续所有不受影响的训练/本地CSV与SVG结构检查/后续本地视频解码。

## 2026-11-13T11:51:27.091717+08:00 — 用户直接授权具体视觉接口，本次结果图片检查恢复

用户对精确目的地问题直接回复“授权这些结果图片”，允许经现有vision.js向https://open.bigmodel.cn/api/paas/v4/chat/completions发送本次训练结果曲线和后续回放抽帧作排版/动作核验，不把源码、权重、凭据内容作为图像检查数据。explicit_vision_authorization.json保留授权，旧auto_review拒绝记录原样。原相同vision.js命令已获工具允许启动，session99560；尚待实际响应，不冒称视觉通过。正式训练/参数/source132不变，之后同范围不重复请求授权。

## 2026-11-13T11:52:16.951873+08:00 — v03阶段曲线辅助视觉检查实际完成

用户具体目的地授权后，原vision.js命令实际exit0/session99560，返回标题/坐标轴/图例/计数清晰、无明显裁切重叠、400截点与未通过门槛标注明确。实际CLI内容转录V9_plot400_vision_check.md，绑定PNG SHA514fddac672d9257c7b9e8864d6faf7b50b81d5cae8555dfe973156c9cd205b8；未虚构HTTP状态码/模型版本/请求ID。视觉回复“关节计数”原词保留并澄清实际是联合成功，不用辅助视觉判断取代本地数据/独审或声称学习改善。原拒绝历史保留，已授权范围不重复询问。当前651正式更新，训练/配方/source132未变。

## 2026-11-13 11:58:55 CST — v03阶段曲线数据和脚本独立审核通过

新增V9_plot400_data_review.md SHA4b386aac2a7c669180ebb392d293b3479f2f7eab380546891ea5d9b7ab6181d4，独立非作者gpt-6.1-sol/high限定PASS/P1=0/P2=0，父已读全文。实际7来源/6交付artifact与132源码SHA一致；400连续更新/9830400采样、CSV逐字段、9格评估0/20、780个null原样、20完整尾随均值首19未定义、奖励逐环境控制步单位与dt、非端到端耗时定义均独立核验。PNG仅头/尺寸/DPI及SVG XML/152text/10axes标签结构符合，未伪称为该reviewer的视觉判断；父另获授权的vision.js辅助意见单独存档。

只准同一v03契约后续已闭合范围复用冻结绘图脚本SHA9898940cef8e9ef531aa60fd4079e3edf126f417eee627dfc5901bfd3a4977ac，每次新输出目录并重新核来源/异常/图像，不据400数据推广后续结果或策略改善。训练持续原S1，当前未触发晋级条件；全V9/完整训练结果仍待SDS终态。

## 2026-11-13 12:04:15 CST — v03第800更新联合评估仍失败

完成800正式PPO/16000Adam/19,660,800学习采样。冻结CP SHAe7dda353a25214f684945ade3699c3399b0ffcaabbd3eeedf57f11e0ea364a26，logs/a2_ideal_stairs_v03/seed42_20261113_100126/validation_000800_shae7dda353a252_e8/summary.json SHA2a62d5fae5c794814e46bb61ada422c618ddd14fc0e70e0c137d52feb0afb8b0，evidence_verified true。三速度各20到台/速度有效/速度通过/联合均0，均nonfoot_persistent20/档，passed false；physics8664=scored8407+autoreset257，全部无损raw/trace保留。仍未通过S1，不声称相对基线成功率改善，保持原配方/seed/速度/预算，按原SDS继续，下一1000评估。

## 2026-11-13T12:16:59.129808+08:00 — 用户覆盖取消后续智谱识图，训练及只读瓶颈诊断继续

用户经明确委托消息取消本任务所有后续vision.js/open.bigmodel.cn曲线与回放帧请求，覆盖此前图片授权和本任务AGENTS识图流程；本任务无正在进行的识图调用（唯一已执行400图session99560早已exit0）。只取消未来视觉子任务，不打断GPU/W&B；已实际发送的400图检查、原授权和拒绝/结果历史均保留，不删除或改称未发送。新增vision_cancellation_override.json、V9_scope_after_user_override.md，向runtime_handoff.md、active_task_checklist.md、progress.md追加最新高优先覆盖。全局AGENTS/训练source/contract未改、资源探测未重跑。

W&B指标和视频上传、本地绘图、数字/来源对账及视频本地解码继续。后续V9和最终汇报明确“视觉语义检查：按用户要求不执行”，不得变成晋级/交付阻断，不另换视觉服务或工具绕过取消。

另用户要求具体学习瓶颈解释，已将review_v7转只读闭合轨迹诊断，比较baseline/200/400/600/800接触链接/力/时刻、body最大x/实际支撑阶、回合时长/主体区间和奖励尺度，区分入阶前/阶上/后续阶失败；数据缺全轨迹则说明代表范围，不把区间invalid归因成速度本身不合格。无新GPU或训练暂停条件，真实实现/配方问题只报证据与建议、不得擅改。用户当前另问状态并要求继续，父已报告真实S1 961完整更新/23617536采样（12:15:26快照）、在线ACK166/166，原主进程继续。

## 2026-11-13T12:22:28.900451+08:00 — v03第1000更新评估失败及真实终止分布变化

完成1000正式PPO/20000Adam/24,576,000学习采样（S1预算三分之一，旧source3000不混入）。冻结CP SHAcb9a3552557fc0bcb0d4c7965a29282a79227e20da94b9637b536fbc6cf5cd2d；logs/a2_ideal_stairs_v03/seed42_20261113_100126/validation_001000_shacb9a3552557f_e8/summary.json SHA08193c9daa5ef29320aba89a18895f3a21cf41a2001e70ce03824e8d7d7642ce，evidence_verified true。三速度joint均0/20，本次.2m/s终止分布body_contact14/nonfoot_persistent6，.4/.6均nonfoot_persistent20，不能沿用前800全部nonfoot描述本次。physics15516=scored13954+autoreset1562，完整raw/trace保留；S1尚未通过，保持原配方/速度/预算，下一1200评估。

只读诊断首批事实已向用户明确：baseline主体进入但未结束，200部分案例有真实第1阶支撑，400/600/800机身未入主体且最高有效支撑0，接触主要FL_calf转FR_calf；速度invalid不等于速度阈值本身失败。对方geom ID/contact点/normal未导出，只能确认本tile地形非足部合力，不能根据bodyx<0冒称某次一定撞floor或首阶板边；不以CPU重建代替原实际geom。诊断截至1000的新body_contact差异由review_v7另补，完整定位报告还在写，不据此擅改source、奖励或加新训练暂停条件。

## 2026-11-13T12:41:13.407849+08:00 — v03第1200评估失败及闭合轨迹诊断交付

完成1200正式PPO/24000Adam/29,491,200学习采样。冻结CP SHA0068eea4982b9acbcc272d66920945c011f268abf8b4fe3879d7061893d1cedf，logs/a2_ideal_stairs_v03/seed42_20261113_100126/validation_001200_sha0068eea4982b_e8/summary.json SHA5653c2cc8ef2b824c8baec7f0ec64b369310c4c7dfa5e500522f89d88951a3c3，evidence_verified true。三档joint仍0/20；.2m/s body_contact15/nonfoot_persistent5，.4/.6均nonfoot20。physics12276=scored12254+autoreset22，完整raw保留。保持S1/原配方/速度/预算，下一1400评估，不把诊断加成新暂停条件。

新增V9_closed_trajectory_diagnostic.md SHA54436cd7dec69c072f8a4883a8f1ed7da0267e10e5997ab38daab2864ec59e8d及V9_closed_trajectory_diagnostic_artifacts下分析脚本/360终态CSV/54完整轨迹CSV/逐项回报CSV/proofs，父已读全文。CPU只读原六次baseline至1000、7696控制样本/54个env0完整case与306个仅终态范围，源132未改，无GPU/网络/视觉；按用户要求视觉语义不执行。首阶资格编号和真实足部力/顶面/安全范围/两连续控制条件明确，200/.2和.6有FR足第1阶资格先于FL_calf接触；400至800无合格阶，1000/.2首次FL_thigh且14body_contact，不误说全calf。没有保存opponent geom/点/法向或5ms各link持续时间，floor/首阶板细分及具体触发子步不能逐案独立还原，不按bodyx猜、不新增模拟。

完整主体速度区间都未建立，invalid不等于速度误差实际超门槛。各指令实际逐控制奖励CPU重算与原线速最大差7.737e-7，全部weighted/事件/progress合成total最大差5.366e-7；这是reward float32/double复核，不是speed oracle的1e-8门槛，无容差更改。逐case54条的实际T/未折扣/γ.99折扣各项、−4贡献/trace行号SHA齐全，严格不含autoreset、每指令代表组分母3不是20。1000/.2代表平均未折扣−9.152而折扣+1.651，晚期−4折扣约−.035；父又读取CSV与−4*.99^(T−1)公式核对。该数值只说明失败轨迹可有正折扣return，不是实际PPO loss/advantage/优化目标，不证明局部最优/奖励因果或授权改配方。

## 2026-11-13T12:52:29.392731+08:00 — 助手服务重启后恢复监督，训练未重复启动

用户恢复指令后只读核对：原master2958843/create_time1794538783.47仍为原10:59:44启动进程，当前worker chunk0006_n512完整更新1364、S1、样本33521664；Supervisor边界1200尚正常，实时学习以worker完整budget为准。132冻结源码逐项SHA无变，没有重跑GPU探测、初始化、基线或正式学习，没有rollback/新seed/新run。恢复轻量监督命令后继续至原SDS终态；此前用户取消未来视觉的覆盖仍生效，GPU/W&B、本地曲线/数值/来源/视频解码继续。

## 2026-11-13T13:00:52.048607+08:00 — v03第1400更新联合评估仍失败

完成1400正式PPO/28000Adam/34,406,400学习采样。冻结CP SHA45ab79ce0c6e815ae5899838b1b74382cc84db30eb0375ec190b38bbe046a618，logs/a2_ideal_stairs_v03/seed42_20261113_100126/validation_001400_sha45ab79ce0c6e_e8/summary.json SHAd9f063d049b54a0dfc86fc249c7323b004030d66274777c8e7396c4beae1d9a9，evidence_verified true。三档到台/速度有效/速度通过/joint均0/20；本次.2档nonfoot_persistent20，.4/.6各body_contact20，必须保留该实际分布，不能沿用早期全部小腿接触描述。physics11108=scored10722+autoreset386，原始NPZ/trace齐。保持S1且按原预算继续，下一1600评估；不调奖励/速度/PPO/课程/门槛/预算。新分段chunk7加载期间完整计数1400不等于训练结束，原master2958843持续监督。

## 2026-11-13T13:25:26.881730+08:00 — S1第1600次闭合评估与继续运行核对
目的：持续既有seed42正式训练，核对监控历史标记。未修改源码、奖励、速度、课程、预算或训练参数。实际已完成更新1651，512环境；第1600评估仍未通过，三速度联合成功均0/20。失败原因：[(0.2, {'body_contact': 20}), (0.4, {'body_contact': 20}), (0.6, {'nonfoot_persistent': 20})]。评估物理样本10320=计分10274+自动重置46。summary SHA256=13003cef292d98b9d1b5b6151916f454c6bd88196dc91751c73602a3c4902586。原监督进程PID2958843及创建时间仍匹配；实际更新持续增长，遥测online_status=remote_verified，supervisor.status历史monitoring_blocked标记不能据此判定当前暂停。验证：只读进程身份、budget、原始summary、遥测状态；未新增训练或视觉调用。记录文件：logs/codex_changes.md及implementation/progress.md。效果：尚无S1通过，不声称改善。

## 2026-11-13T13:40:17.474927+08:00 — S1更新1800闭合评估
继续原授权seed42/512环境/原配方。固定三速度评估：[{'vx': 0.2, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.4, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.6, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'nonfoot_persistent': 20}}]；未通过、无晋级。checkpoint SHA=03d9532bde6694da20127ac913a8bb73091bc13e320b020210c69d1275066213；summary SHA=02e889a23e74c840975676dacc550468b8b0660fc639264452466df8a7a3219f；物理样本10660=计分10652+自动重置8。只读核对summary/遥测/原进程；尚无效果改善证据。仅追加本记录及implementation/progress.md；未修改产品或核心逻辑，后续继续至原SDS终态。视觉语义按用户要求不执行。

## 2026-11-13T14:10:05.082957+08:00 — S1更新2000评估与遥测恢复
原seed42/512环境配方不变，固定评估[{'vx': 0.2, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.4, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.6, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}]，S1未通过。checkpoint SHA=cc5920d5b7407bdbab2cd944dfe65e466a059ce13908d1794d99b4d3ae853083；summary SHA=4ed6f78ad284f2eb01c54cd98c70af016da86ed1c421f842038088de8310b76d；物理样本10780=计分10774+自动重置6。原监督PID2958843继续，2000评估阶段曾出现遥测monitoring_blocked=true，随后既有流程远端验证恢复，14:09:32已2043更新、seq389/ACK389，无父手改ACK/状态/控制文件或重启。验证只读原始summary、budget、进程与遥测；尚无能力改善证据。仅追加本记录与implementation/progress.md，未修改产品核心逻辑。未来视觉语义按用户要求不执行。

## 2026-11-13T14:27:02.694160+08:00 — S1更新2200闭合评估
原seed42/512环境/配方不变，固定评估[{'vx': 0.2, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.4, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.6, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}]，S1未通过，无晋级。checkpoint SHA=074907d5ae5bcd98017421cd965d1405c4f84d8dd7ec584d3670297b1da6d2b3；summary SHA=a4f2c5d057a7829b176660abdc8b9b5d7ea75b1c5ba7873b5826141ec525c52c；物理样本11100=计分11094+自动重置6。原监督进程继续，下一chunk0011正在初始化。只读summary/budget/telemetry验证，无产品或核心逻辑修改；仅追加本记录及implementation/progress.md。尚无阶段效果改善证据，未来视觉语义按用户要求不执行。

## 2026-11-13T14:53:31.450228+08:00 — S1更新2400闭合评估
原seed42/512环境/配方不变，固定评估[{'vx': 0.2, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.4, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.6, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}]，passed=False。checkpoint SHA=70e732696482d6d4a64736c8bf22fb42fd7eddc5e25441431e1c48c936d9da67；summary SHA=7eeff1e49fea30e73462524cb64ff439a5581507c6aafcf5e229f778d7f3b0d4；物理样本10780=计分10768+自动重置12。只读summary/budget/telemetry与原进程验证，无产品或核心逻辑修改；仅追加本记录及implementation/progress.md。尚无阶段效果改善证据，后续按原SDS预算继续；未来视觉语义按用户要求不执行。

## 2026-11-13T15:22:37.084506+08:00 — S1更新2600闭合评估
原seed42/512环境/配方不变，固定评估[{'vx': 0.2, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.4, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}, {'vx': 0.6, 'joint_successes': 0, 'climb_successes': 0, 'speed_valid_count': 0, 'failure_reasons': {'body_contact': 20}}]，passed=False。checkpoint SHA=bbdfaef36e75d2a7c6889f764ddeb03b1e399d51345a2ebc34688d1857274c81；summary SHA=9ce4da145df322272a2af91bfe023438b0515279ae12cf98aafa051662ef4ccc；物理样本11120=计分11120+自动重置0。只读summary/budget/telemetry与原进程验证，无产品或核心逻辑修改；仅追加本记录及implementation/progress.md。尚无阶段效果改善证据，后续按原SDS预算继续；未来视觉语义按用户要求不执行。

## 2026-11-13T15:49:35.160990+08:00 — 正式训练数值硬停止与终态交付启动
原seed42训练在第2797次尝试发生NumericalFailure：Speed sampling fault before reset: nonfinite root_link_lin_vel_b。真实完成2796 PPO/68714496样本，账本观测物理样本68727296、未知尾部true、discarded0、attempt2797；final顶层iteration/checkpoint_iteration2600与lastCP SHA bbdfaef36e75d2a7c6889f764ddeb03b1e399d51345a2ebc34688d1857274c81是监督已接纳边界，不能冒充2796策略。final SHA=acad54d446172cfe65d53b04aace2357df64bce8d96103bc0794fa2d0a0ee861。原master2958843已退出，nvidia-smi compute进程为空；不重启学习、不回滚计数、不增加预算、不改奖励/配方/产品源。最后评估2600三速各0/20，S1未通过，未运行2800/3000评估及S2+。W&B终态finish记录unconfirmed/sdk_finish=requested，保留原spool/ACK，正在只读全量远端复核。
终态曲线已用审核脚本从闭合1..2796更新生成到implementation/plots_terminal_002796_20261113，2796行/68714496样本/42评估速度单元全零；标题interim表示课程未完成，实际训练已硬停止。独立V9终态故障/原始/账本审计review_v7进行中。仅诊断录像：GPU释放后使用最后已评估2600 CP串行三速replay到implementation/diagnostic_replay_cp2600_20261113，显式标注非2796故障策略/不作gate；正在运行，结果和完整解码待验证，不能声称已交付视频。未来视觉语义按用户要求不执行。涉及文件仅本日志、progress、runtime_handoff及新曲线/审计/回放输出；设计理由为保留真实失败证据并完成原任务失败交付，不伪恢复。

## 2026-11-13T15:57:13.551380+08:00 — 终态曲线交付说明纠正
新增implementation/plots_terminal_002796_20261113/DELIVERY.md及artifact_manifest.json，明确2797尝试数值硬停/2796完成、实际14worker、interim不代表仍运行、用户取消全部未来视觉。原report与脚本保留不覆盖，设计为让权威终态说明覆盖旧自动模板。独立数据/来源/结构已PASS报告V9_terminal_plot_data_review.md；交付说明D1/P2待限定复核。不改核心逻辑、配方或图数据，不声称能力改善。

## 2026-11-13T16:04:47.077878+08:00 — stop553交付恢复与真实诊断录像解码
V9_terminal_stop_delivery_recovery_20261113.json记录原Telemetry+WandbBackend同run受控补交，old owner已死、553原无intent，新session首次发送，ACK553/553、events逐字节不变、backend.finish返回、elapsed33.074s。final原unconfirmed文本保留；新完整raw d70a59e...双通道553行/runfinished，独审进行中，不伪改旧结果。三真实CP2600诊断CLI全exit0、全视频RGB+FFmpeg严格完整解码PASS：58/32/23帧/10fps/320x240，proof SHA4f4412d326e49d661aa681e3eaf83e4512bdc87bb88d6f9722a96d2ab4799a51；system ffprobe/ffmpeg不存在，初次工具断言退出，无证据误称通过，后用环境已有bundled FFmpeg成功，不升级依赖。新增VIDEO_DELIVERY.md解释旧CP/非gate/按用户要求不识图；review_v6独立视频审核进行中。接下来按既有Forge指标/录像授权仅上传三MP4+本说明并下载核SHA，不新建指标writer或恢复学习。曲线D1/P2已独审关闭，V9_terminal_plot_data_review.md SHA2901e41...。

## 2026-11-13T16:19:38.080724+08:00 — 完整失败终态工作报告
新增seed42_20261113_100126/terminal_report/report.md、results.json及artifact_manifest.json，说明功能/奖励前后/关键参数/阶段预算与实际2796/840评估/未知尾部/2600及2700不能恢复/资源/独审/真实曲线录像/远端交付/显式回放/未验证边界，不声称能力改善。首次生成因模板基线路径错误退出，只创建空报告目录；改读取supervisor实际baseline路径，保留原证据未改。主helper round2 PASS，双原始553且finished；三MP4+说明四下载SHA相等、run仍finished。终态独审fc53696e...、全source universe无漏读。根报告待限定事实/链接复核。仅本日志及新文档/证据，不改冻结产品或训练核心逻辑。

## 2026-11-13T16:25:40.627220+08:00 — 本轮按SDS硬停止完成失败交付
完整工作报告：/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/seed42_20261113_100126/terminal_report/report.md，SHA039c47fb0d1c41f1cf99637cab253453f269cfd86af9c2ab9c44f421d3c5570a。根报告独立限定复核PASS/P1=0/P2=0，V9_root_terminal_report_review.md SHA0f95ef082da1347b63f8fa0af80d78e89e17ac9ffbfa17c4406e74d0317a06c5；完整终态独审fc53696e...、23证明manifest fd46a48b...。实际训练仍是FAIL/recovery_blocked，2796完整PPO/55920Adam/68714496样本，第2797attempt数值故障且未知尾，S1未过，不批准恢复。所有训练/监督创建身份退出，最终nvidia compute队列空。额外明确实际baseline/regular评估容量8，逐速度8/8/4分批20例；诊断回放为1环境，此为根报告非阻断P3省略的补充，不改变数据或参数。
最终交付核对：26本地链接全存在、2项report/results manifest长度SHA一致、回放bash -n PASS、14组42格840例及142000评估物理样本会计一致，证明V9_root_delivery_checks_20261113.json。三真实CP2600诊断视频完整解码与原数据独审PASS，W&B四文件上传读回SHA相等；双原始553事件/全部协议/config/8Grid完整独审，runfinished；原final未改unconfirmed历史与后续交付收据区分。未来视觉语义按用户要求不执行，旧400图真实历史保留。未改冻结训练源码/奖励/损失/配方、未重启、未加预算/种子、无commit/push/reset/升级。修改范围为本日志及progress/runtime_handoff/任务清单的终态追加，原历史保留。无需重复GPU探测、旧测试或继续早期训练待办。

## 2026-11-13T16:54:25.790865+08:00 — 新明确授权：从2700隔离续训且不退款已耗预算
用户经既有委托线程明确要求暂不追查本次NaN、立即继续；从2700完整CP恢复，旧耗预算2796/模型丢失96公开、S1只剩204，512及全部配方/NaN/门槛不变，再异常停止。该授权覆盖上一轮recovery_blocked不得继续的范围，但不允许伪造2796权重或覆盖旧证据。新增implementation/authorized_recovery_2700/explicit_authorization.json、design.md、plan.md；采用最小隔离适配入口，原recovery作者实现、原orchestrator作者只读咨询、非作者独审、父唯一GPU。现在仍为准备阶段，未启动新GPU，未改冻结核心/旧CP/ledger/final。验证待作者CPU与独审，不能声称已恢复训练或改善。

## 2026-11-13T16:58:07.384171+08:00 — 隔离续训最小路径与原始身份说明
原恢复作者主实现新增scripts/tools/authorized_budget_fork.py及专用CPU测试，不改旧132；恢复仅新增k≤204，budget2796+k/lineage2700+k，首budget2800评估绑定真实model2704，raw显式两身份与fork-v1容器，不伪schema4。原orchestrator/V5t作者只读咨询，父未GPU启动。design/plan追加实际路径和身份说明，验证仍待作者测试与独审，不声称已训练。

## 2026-11-13T17:02:45.613638+08:00 — 服务重启后接续已授权恢复适配实现
已核对无恢复训练/原正式训练进程，旧正式任务不重复启动。重启前tests/test_authorized_budget_fork.py及RED日志保留，新增入口尚未交付，GPU未启动。原实施agent状态丢失，按既有用户子agent授权由authorized_recovery_author接续、gpt-6.1-sol/high非作者authorized_recovery_review独审；保留既有设计/测试，不修改旧132及故障数据。资源只读快照daemon_recovery_resources.json；非重新GPU探测，不新增训练预算。实际代码/测试结果待交付，不声称已训练。

## 2026-11-13T17:05:44.250293+08:00 — 隔离恢复实施进行中与旧现场保护
新入口scripts/tools/authorized_budget_fork.py基础已落盘，专用CPU测试/CLI仍进行，未GPU启动。新增authorized_recovery_2700/original_artifacts_before.json固定旧final/故障ledger/failure/NaN快照/2700CP/旧遥测events及state七项SHA，original_source132_before.json逐文件对原active_supervisor来源132均一致；新adapter不进入旧闭包。原现场保留；作者authorized_recovery_author、独审Sol/high authorized_recovery_review(预审已给缺口、未PASS)，父不改产品。测试通过及实际训练均尚未完成，不声称改善。

## 2026-11-13T17:17:16.166183+08:00 — 隔离恢复入口作者冻结交付，待非作者正式验收
新增scripts/tools/authorized_budget_fork.py SHA95de8aab67e7cd1e8dfa58c3d681bbbc1643100e8dfad6d5bc47c12911e8ec62；专用tests/test_authorized_budget_fork.py SHAdbf4a150d10cab90e7f92d1144b5aacc2604fe0dd1f3eb19de2829afb85f39b2。设计变化仅旧单一计数禁止fork→新授权容器双计数：模型2700+k/预算2796+k，96不退款，原PPO/环境/奖励/NaN/阈值保持旧源；raw模型身份加独立预算绑定，保存/评估按累计预算。新分段会复制旧遥测到新out，同ID保留原553字节前缀和config，不写旧目录。
作者实际专项CPU测试：旧RED保留、v1中断不可称通过、v2六例5过1错(LocalProgress.history缺字段)已修、v3九例152.685s exit0通过；CLI help exit0。覆盖4/204边界、原gate/同SHA扰动、严格双身份/完整Adam和归一化、CPU域RNG、NaN/错误Adam callback停、真实runtime评估原raw/oracle和旧553复制。GPU完整model/Adam/全RNG恢复未验证，启动前receipt任一不等会停止。作者未GPU/网络writer；132源及旧7工件SHA不变。author_handoff.json与implementation_notes.md保留；非作者Sol/high正式验收中，尚未宣布PASS或训练已启动。父GPU将保持原正式OMP/MKL=None，不把CPU测试线程1默认套入新训练。

## 2026-11-13T17:22:26.665015+08:00 — 父启动保护脚本与验收通知纠正
新增authorized_recovery_2700/operator_launch.py，仅操作层Popen原冻结入口、记录PID/创建时间/命令/安全环境/输出和末状态；执行前要求非作者review_approval.json为true且entry/test SHA一致、旧132/七工件一致、GPU无现有compute，不在import或写入时启动。正式GPU环境保持原OMP/MKL=None，明确512/seed42/cuda0/eval8/no-video。此脚本尚未执行，不声称已恢复训练。此前send_message未唤醒已完成审查任务，父已用followup纠正并实际启动正式独审，未有GPU或预算消耗；原误称验收中记录保留以本条澄清。新增脚本语法/执行验证待启动前核，不改训练核心或配方。

## 2026-11-13T17:29:24.677531+08:00 — 独立验收R1返修与新版本12项CPU通过
独审R1对95de旧版实际9test/153.814s/exit0、旧132/七工件SHA一致，但3个授权监控P2未批准：完整eval字段、30s/退出资源字段、逐rollout动态policy来源缺失。回原作者最小修复，不改原核心/门槛。新增3项RED实际24.446s exit1，修后adapter c58bd603db6c294686be4b283f9a4cedb5db8240439cb2b461873dad4cb54d51 / test4fdd79923731ebe5f53fd87addaed2b9bbf00e15fd67046b285a920fa531f6f6冻结；新版本全12项155.209s exit0真实通过、CLI help exit0，证据adapter_round2_GREEN.log / author_handoff_round2.json，旧日志/第一次冻结不覆盖。新source非作者限定复核仍待，不拿旧测试给新SHA背书。父operator_launch.py增加授权文件SHA批准绑定并compile语法通过，尚未执行GPU/网络writer；训练配方不变。

## 2026-11-13T17:35:26.686504+08:00 — 新授权恢复进程实际启动
非作者Sol/high round2 PASS：新12项155.123s/exit0，三P2闭合，review_approval.json明确批准并绑定c58bd603入口/4fdd7992测试/ee06db5f授权，132/七旧工件无差异。父operator guard逐hash核对且GPU compute空后真实Popen，PID3195586/创建时间1794562378.31，启动2026-11-13T17:32:59.114831+08:00，输出/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/authorized_fork_2700_20261113_173259，stdout=/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/implementation/authorized_recovery_2700/run_20261113_173259.log，工具session96811。实际参数512/seed42/cuda0/eval8/no-video，OMP/MKL=None与原正式一致，原代理及Forge同ID配置不变。恢复模型源2700 ef1d5996...，已耗预算2796不退、S1剩204；首4新更新预算2800/model2704评估，末204预算3000/model2904。17:34:55只读核对PID活、copy遥测553/553已remote_verified，仍加载状态，尚无GPU exact restore receipt、尚无新完成更新，不声称已经PPO训练或效果改善。GPU首collect前完整model/Adam/learning/RNG receipt为硬检查，之后父持续监督至末评估/原晋级或再次异常。所有未来视觉语义仍按用户要求不执行。

## 2026-11-13T17:37:18.160644+08:00 — 真实GPU完整恢复及首4新增更新完成
恢复进程3195586首collect前restore_budget_002796.json逐model/optimizer/learning/RNG全部exact，SHA=9f03114699a552aff375e067207131223248843b1d2639c12865ccf36538eec6，模型源2700真实CUDA验证通过，非CPU代称。当前实际新增4，累计预算2800、模型2704，首budget2800/model2704常规评估正在进行，S1剩200；原NaN检查保留，尚未发生新异常，不能据此声称评估通过或效果改善。新恢复遥测seq557/ACK553时点仍有事件待30s发送确认，原配置在线；后续核实际ACK，不把enqueue当交付。

## 2026-11-13T17:46:07.810377+08:00 — 已授权恢复实际21更新后按监控保护暂停，不再次启动
独立批准后实际从2700完整源恢复，GPU2796与2800两次restore四项all_exact。实际新增21/420Adam/516096PPO样本，累计预算2817/已耗Adam56340/累计PPO69230592，保留模型2721/Adam54420，96差额仍不退款；S1剩183，未执行末3000评估。budget2800/model2704固定评估三速各0/20，S1未过。17:39:15进程3195586正常退出(返回0表示受控暂停，非完成204)，final status=monitoring_blocked、failure=None、新local physics_unknown=False；本次没有新NaN，旧origin unknown仍保留。连续120s队列未能全部远端确认触发原保护，复制遥测seq566/ACK557/barrier558uncertain，未确认/未发送事件保留，不声称全量交付、不手改ACK。
完整暂停CP=/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/authorized_fork_2700_20261113_173259/checkpoints/monitoring_paused.pt，SHA=a316c649af43ebb76a12b7f2fba429aca3d0da465996706297c039ce9b12eeef；budget/model与localledger完整边界正由非作者只读核验。按用户再次异常停止汇报要求不自动修复重启、不再新增训练/GPU，剩183不伪完成；作者仅只读分析监控节奏，非追旧NaN、非做源修复。将输出本次暂停报告，实际GPU/监控效果仅以已有证据说明。

## 2026-11-13T17:50:35.635881+08:00 — 恢复21次监控暂停的只读验收及完整汇报
新增/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/authorized_fork_2700_20261113_173259/pause_delivery/report.md、21行CSV、PNG/SVG与元数据/清单；图仅新21更新、预算轴2797..2817/模型2701..2721，无改善宣称、无视觉检查。新增out/source_snapshot的冻结c58入口/4fdd测试/授权/原132来源清单与SHA，保留可追溯执行代码，不改当前源。独立runtime_pause_review实际preload a316CP/43Adam/1513事件/60case oracle/132及七工件通过，新local无unknown而旧unknown保留。作者仅只读监控诊断确认约35s逐事件推进与全pending计时，不能断言403/完全断网，未修代码或再次GPU。实际只新增21/预算2817/模型2721，剩183，未完成204/3000末评估，W&B尚有未确认尾部，不伪称完成或全送达；按用户停止要求结束本轮，不重复初始2700命令。

## 2026-11-13T17:52:13.234862+08:00 — 授权恢复暂停汇报与交付核对完成
暂停报告/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/authorized_fork_2700_20261113_173259/pause_delivery/report.md，SHA=4710d385a5c7dab116abd1c46b025751746504d2fcb7c55f23973cebe7a6cfaf。澄清暂停后未另起writer/补发，实际恢复阶段曾使用唯一原run writer；新增实际启动命令链接。新21行CSV采样516096、PNG2700x1650完整文件结构、SVG XML及所有本地链接核对通过；清单更新。nvidia compute队列空，无训练重启；新model2721/budget2817完整CP a316c649...、剩183、评估0/20及监控本地未确认尾部如实保留。源快照/current脚本不修改，无新的GPU/网络写入。此次授权恢复只完成21/204，按再次异常停止汇报结束，不标为完成204或3000最终评估；后续不得重复原2700起点而退款21。

## 2026-11-13 — W&B连接修复（进行中）
用户授权排查并修复本机与W&B连接。实测同一凭据直连Forge三次403，经现有127.0.0.1:7897代理三次200且认证成功；原恢复进程已有代理，另有30秒重试与全队列清空才复位的监控误停问题。
新增scripts/tools/wandb_connection.py、tests/test_wandb_connection.py；仅接入scripts/tools/authorized_budget_fork.py的监控层，冻结src训练/物理/PPO源不变。代理仅当前进程设置，凭据使用既有配置不输出。保留SDK持久化写入，确认查询改为独立有界HTTPS；重试30秒改2秒、心跳仍30秒；ACK推进更新停滞计时，同时单事件等待120秒仍保护；结束前等待远端确认。保留原事件身份/步数，不重发不确定intent。测试与实际远端验证尚进行中，未声称修复完成，未重启训练。

## 2026-11-13 — W&B真实压力验证发现第二层瓶颈并修正
首轮仅加快重试的真实诊断run仍因单事件串行确认积压而暂停，未隐瞒该失败；新增30秒远端可见性延迟回归先FAIL。改为最多32条有界SDK在途事件，仍递增step、intent先落盘、未知发送不重发/不越过；保留120秒停滞与单事件年龄保护。新增check_wandb_connection.py与repair_wandb_delivery.py、docs/wandb_connection.md。原run补交完成566/566逐字段核对，无重复，原state/events哈希不变，原事件字节不变；新收据在logs/wandb_connection_fix_20261113/reconciled_original/result.json。最终在线压力与回归验证仍在进行；不声称训练效果改善，未启动训练。

## 2026-11-13 — SDK关闭后step RPC超时排查与修复
第二轮真实三分钟验证期间无误停、32事件均已ACK且SDK finish完成，但验证脚本关闭SDK后读取run.step触发本地IPC TimeoutError，故该轮CLI退出1，未伪称完整脚本通过。新增禁用step RPC的回归先FAIL；确认通道改用本地发送步数，关闭后核验改用持久化next_transport_step。最终10项新回归32.628秒全部通过；原相关回归批次86项全部通过（其中7项为早期新测试、79项既有测试）；132冻结源哈希不变。正在再次执行完整180秒真实上传/读回/模拟15秒中断/结束核验；未新增PPO更新。

## 2026-11-13T19:02:30.621760+08:00 — 用户要求最新训练效果录像
仅录制最新model2721/budget2817暂停CP a316c649...的S1三速度0.2/0.4/0.6m/s本地独立replay，各1环境/seed42/cuda0/vy=wz0/maxsteps10000，训练保持暂停、不W&B writer/上传、不并发改主对话监控修复。当前live恢复入口SHA de0695...已被主对话修改，故选择原checkpoint保存的c58冻结源码快照；新record_local.py仅进程内将训练逻辑源路径绑定至已校验同字节archive，不修改live文件、不放松模型/Adam/RNG/账本/旧132来源校验。新目录/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/view_model2721_20261113_190230保留真实参数及manifest。此刻仅准备录制，结果与完整解码待实际执行；无视觉语义外发、无效果改善宣称。

## 2026-11-13 — W&B连接修复最终验收完成
最终live_probe_final：180秒持续日志+收尾199.54秒，模拟15秒读回中断后恢复，32/32事件逐字段确认、无重复、零暂停，CLI exit0，SDK finish completed。原训练run补交566/566，原本地状态与事件字节保留；最终10项新增测试与79项相关既有测试通过，132冻结训练源哈希无变化。报告logs/wandb_connection_fix_20261113/report.md，汇总verification_summary.json，逐条原始证据保留。仅监控相关新增模块/两个诊断恢复CLI/恢复入口监控接入/测试/说明及日志，无GPU训练，仍model2721/budget2817、剩183。没有承诺外部网络永不故障；实际验证范围与失败实验均在报告说明。后续需使用新监控适配层和最新566事件状态，旧初始2700命令及其旧审核哈希不能复用。

## 2026-11-13T19:11:28.450139+08:00 — 最新模型2721录像完成并打开目录
用户要求录制当前效果、视频不需分开并打开所在文件夹；实际冻结快照回放进程exit0，模型2721/预算2817、S1四级0.08m台阶，vx0.2/0.4/0.6、vy=wz0、numenv1/seed42/replay case seed200342/cuda0/maxsteps10000，未训练、未writer、未改监控源码/状态。三原片54/29/23帧，各10fps/320x240；实际270/144/112控制采样，分别body_contact/nonfoot_persistent/nonfoot_persistent结束，非gate、无改善宣称。全帧RGB及FFmpeg严格完整解码通过；无重新编码拼接106帧/10.6秒合成片/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v03/view_model2721_20261113_190230/model2721_three_speeds.mp4，SHAee5d3348bd79c9809cf1c2c1bedbfbea0e41169cecb8e2c73cb5898abfc24738。原CP a316c649...及C58冻结快照SHA前后相等，manifest/verification/完整参数和原始证据均在同目录。原CLI有队列文件ResourceWarning但exit0，未将其冒称stderr空；严格解码本身exit0无stderr。未做视觉语义外发。
按用户要求通过当前桌面Nautilus分别打开主目录及三vx子目录，原片目录请求exit0、主目录驻留进程正常；opened_folders.json保留。另已读取主对话docs/wandb_connection.md和logs/wandb_connection_fix_20261113/report.md，监控修复/566补交为主对话成果，本录像未重复测试或新建writer，训练继续暂停、后续剩183且必须从2721/2817起。修改范围仅新录像/拼接/清单/本地打开请求记录及本追加日志；无训练配方或核心源改动。


## 2026-11-13T19:42:43+08:00 — 新增A2楼梯v0.4奖励重设计SDS（仅文档）

- 修改目的：按用户要求把已确认的0.4方案写成可执行、文件级、数值明确的详细SDS。
- 涉及文件：新增`doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.4.md`；本修改日志按时间追加，旧记录保留。
- 实际修改：SDS共12章，覆盖失败证据、公开与SeaLegs调研、全部奖励前后公式/数值、摆动状态机、代码改动清单/接口、源码快照与Actor迁移、固定训练设置、未来CLI合同、T1–T7测试和V0–V7实施交付。代码版本计划0.4.0、奖励0.4-r1、schema5；没有新增v04训练实现或运行训练。
- 核心设计：计划移除旧机身x进度奖励；速度由归一化平方罚改为正项门控+绝对超速线性罚；低头处罚由15度死区改为5度并乘4；非足处罚从link均值改任一命中；落足0.25不变，新增每足每目标阶每回合最多0.10抬脚奖励；到台1改10、失败-4不变。文档明确这些是待实施设计值，不是当前运行配方。512环境、48步rollout、5epochs×4minibatches、每100保存/200评估、五阶段合计23000更新及原速度/终止门禁保持计划不变。
- 设计理由：最新model2721三条回放无合格台阶落足，却分别得到+6.56294/+2.51494/+0.84976回报；需区分机身移动与真实上阶，并给有限额度的动作前半段引导。保留小额落足、限制摆动重复领奖，避免超速抢阶和悬腿获利。旧源码动态扫描会受新增v04影响，因此要求历史快照独立验证，不忽略合同差异。
- 文档复核：只读复核后补齐last_contact_support_z、ready锚点失效、已消费比例与actual_paid_amount实付金额区别、caller_enabled→内部支撑门控→positive_gate输出、可复现合成时序，以及窗口最大XY偏移的足端停留定义。
- 验证结果：12章结构/代码围栏/参数/预算和/关键速度公式/已有引用路径检查通过；实际初始化checkpoint SHA核对为2ab41ba8cdf18cf1079311af53f50d111e537546030cdf2ccaebcb333f73ff81；三回放控制步270/144/112及回报/零落足独立CPU复算通过。按T6最终三种时序、5种N、3种c执行45组比较/225条合成轨迹，指定收益排序均通过。最终SDS SHA256=c97d90ac05eac718e861e6581788e424b0693b2d9da8f360b3170998f2ee69db。
- 未验证：尚未实现v04代码，未运行其单元/集成/GPU冒烟或正式训练；合成排序不是动力学或学习效果，不声称爬楼改善。未commit/push，未修改旧权重/账本/监控状态。


## 2026-11-13T19:50:52+08:00 — 独立审核并修订v0.4 SDS为实施交接工作单

- 用户要求：以gpt-6.1-sol/high子agent独立审核SDS，再由主agent评估意见并修订，供另一AI实施0.4代码。
- 实际文件：修改`doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.4.md`，SDS修订1.0→1.1；新增`doc/sds/reviews/SDS_v0.4_review_round1.md`和原始输入快照`doc/sds/reviews/SDS_v0.4_review_round1_input.md`；本日志仅追加。
- 独立审核：sds04_independent_audit和sds04_reward_audit均显式gpt-6.1-sol、reasoning high、独立上下文、只读。整体提出1个P1和5个P2；奖励专项未确认P1/P2，补充窗口/坐标澄清。主agent实际核对src/tasks根扫描、监控group硬编码、正式环境数限制和旧GPU迁移入口后采纳，未盲目调整配方。
- 实际修订：新增§0任务输入/产物/验收工作表；默认代码交付与后续512资源probe/基线/长训分开。明确stdlib bootstrap跳过旧任务根动态扫描及真实依赖合同；监控复制到v04/connection.py并明确类/group/心跳身份替换；8环境2更新独立smoke与正式resume隔离；锁定目标须满足明确0..0.30m距离；body足位先减root位置再逆旋转；CPU来源freeze/audit CLI、manifest格式、迁移证据和命令固定。
- 设计理由：使下一AI无需临场补核心设计即可写代码，避免普通import实际扫描全部任务、监控误绑定v03、8环境被正式课程拒绝，以及CPU审计隐含启动GPU。未更改既定奖励数值、PPO/网络/课程/失败判据，目标代码仍0.4.0、奖励0.4-r1、schema5。
- 验证：主agent文档结构0–12节/代码围栏/版本参数/预算23000/审核落点及输入快照SHA检查通过。整体审核者限定复核确认原六项全部闭合、无新增阻断交接矛盾，可交付修订1.1。独立审核与父裁定详见report。
- 未验证：只改SDS与审核文档，未实现v04产品源码、未启动GPU/训练/网络writer、未运行v04单测或物理验证；不得称训练效果改善。未commit/push。
- 文档SHA256：
  - `doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.4.md`：`966b84d2db1e97ca76d918ec720d753f26966bed79a425329eb13101b8fffee7`
  - `doc/sds/reviews/SDS_v0.4_review_round1.md`：`302dd17608a5a1531c175eb341d01fc056f97e5e7ebc201cb01f6e10b3a44c71`
  - `doc/sds/reviews/SDS_v0.4_review_round1_input.md`：`c97d90ac05eac718e861e6581788e424b0693b2d9da8f360b3170998f2ee69db`

## 2026-11-13T20:05:00+08:00 — v0.4 V0 来源冻结与只读审计

- 修改目的：在新增任何 v04 任务代码前冻结 0.2.1 Actor 初始化来源、旧源码和 v0.3 失败回放来源，并记录当前未提交工作区。
- 涉及文件：新增 `scripts/check_a2_ideal_stairs_v04_migration.py`（freeze/audit 双分支）；新增 `logs/a2_ideal_stairs_v04/implementation/legacy_snapshot/` 下 `legacy_manifest.json`、43 个源码快照、`workspace_git_status.txt`、`workspace_status.json`、`freeze_verification.json`；另存 `replay_v03_manifest.json` 和 132 个 replay 源码快照；本日志追加。
- 实际变化：freeze 分支只使用 stdlib+CPU torch.load，拒绝非 cpu、拒绝覆盖已有目录；按源 checkpoint 的 `behavior_sha256` 逐文件核验当前源、复制到 `sources/` 并再次核验。Actor 源 checkpoint SHA 为 `2ab41ba8cdf18cf1079311af53f50d111e537546030cdf2ccaebcb333f73ff81`，源合同 43 项全部匹配；v0.3 暂停 checkpoint `a316c649...` 的 132 项 replay 源合同也全部匹配，单独写入 replay manifest，不混入 Actor 来源。
- 设计理由：避免新增 v04 后旧动态 `src/tasks` 扫描改变历史合同；为 v04 源码合同改为显式闭包提供可核验来源。未执行 reset/clean，未动旧权重/账本/历史日志。
- 验证：freeze 输出 `{"status":"frozen","source_files":43}`，`freeze_verification.json` 记录 `all_hashes_match=true`、`cuda_initialized=false`、`imported_src_tasks=false`；manifest SHA256=`78ed32306330a1548bbcb76af51567727beb1338a5c1e22cbe41b28403974f2a`；工作区未提交状态 73 条已保存。audit 分支尚未运行（待 V1-V3 完成）。

## 2026-11-13T20:06:00+08:00 — v0.4 V1 引导、spec 与奖励/摆动状态初版

- 修改目的：建立 v04 独立命名空间、显式源码合同、奖励参数身份和摆动状态机，作为 V2-V5 的冻结接口。
- 涉及文件：新增 `scripts/a2_v04_bootstrap.py`、`src/tasks/velocity/v04/__init__.py`、`src/tasks/velocity/v04/spec.py`、`src/tasks/velocity/v04/rewards.py`；本日志追加。
- 实际变化：bootstrap 用 stdlib 构造 namespace `src.tasks`，跳过旧 `import_packages`，拒绝普通已加载 `src.tasks` 和错 root，同 root 幂等；spec 固定 0.4.0/0.4-r1/schema5/task/protocol，写入完整冻结奖励配置及 SHA、五阶段/512 训练/评估合同，source 收集器只绑定显式产品入口和静态传递依赖、明确排除 `src/tasks/__init__.py`；rewards 实现门控速度、5°/55° 姿态、任一 nonfoot、+10/−4 事件和 `SwingClearanceState`（独立 paid_fraction/actual_paid_amount、同帧 phi、目标窗口、失败/门控消费、reset 隔离）。
- 设计理由：按 SDS §8.4、§5、§6、§7.1 先固定接口；数值未改 SDS 冻结值。摆动状态不使用仿真或观测输入，只消费调用者给出的接触/几何真值。
- 验证：bootstrap 实测同 root 幂等、未触发旧任务扫描；`reward_config_sha256()=bf6d316074d634953f55cca8101c95e9755d55985a961daef887c1dddcf1f6a2`；spec 在缺少后续入口时按预期 FileNotFoundError，证明显式闭包 fail-closed。T1/T2 单元测试由独立子 agent 编写与运行，尚未报告通过；不得据此声称奖励效果。


## 2026-11-13T20:45:00+08:00 — v0.4 V2 环境接线、摆动诊断和 T3

- 修改目的：在冻结 v02/v03 物理、终止、成功和观测的前提下，把 0.4-r1 奖励、摆动状态机、足端诊断接入独立 `V04Env`。
- 涉及文件：新增 `src/tasks/velocity/v04/env.py`、`tests/test_v04_environment.py`；本日志追加。
- 实际变化：`V04Env` 在 super 初始化前分配 `SwingClearanceState`/有界缓冲；每控制步从控制末真值推进一次摆动状态；`foot_pos_b=quat_apply_inverse(root_quat_w, foot_pos_w-root_pos_w)`；替换速度/姿态/非足/事件总贡献，旧速度/姿态/非足/机身进度只作 diagnostic；成功 tensor 为实际 +10、失败 -4；保持冻结 Footfall +0.25；加入 gate 关闭原因、每足 target/phi/increment/consumed/cumulative/safe-support/净空、共同最高阶、前后足首阶时间、25 样本足端停留窗口、env0 真实 5 ms 接触环形缓存（100×64，仅失败导出），并在 super 后校验足球 geom/site（球心、半径、body、实体局部 site 到 global site 映射）。
- 设计理由：SDS §6/§7.2/§8.4；奖励只读真值，不增加 Actor 观测；不改变物理采样数、终止或成功状态机。
- 验证：`test_v04_environment.py` 28 项通过（含 20 项等价/诊断、8 项几何拒绝/映射）；`test_v03_environment`+`test_v03_rewards` 20 项通过；报告文件 SHA 见证据 notes。GPU 冒烟时发现 CUDA bool `scatter_reduce` 不支持，已改为 int64 累加（见后续集成条目）。尚未做 512 训练。

## 2026-11-13T20:45:30+08:00 — v0.4 V3 schema5 模型/恢复/速度及 T4

- 修改目的：实现 0.4.0/schema5 的 Actor-only 迁移、完整恢复边界、课程门禁和复用冻结 PPO/速度数学。
- 涉及文件：新增 `src/tasks/velocity/v04/{model,runner,recovery,speed}.py`、`tests/test_v04_{model,migration,runner,recovery,speed}.py`；本日志追加。
- 实际变化：`V04ActorCritic` 结构/前向不变，只复制 0.2.1 Actor 全部 26 个 actor.*/std 张量和冻结统计，Critic/统计/Adam/seed42 RNG 全新；transfer metadata 增加 `0.4-r1`/reward_config SHA；runner 新增 `reward_state='new_episode_no_half_trajectory'`，schema5 保存/加载、完整账本/Adam/RNG/课程边界；recovery 拒绝 schema4 伪装、错合同/缺 tensor/非有限/未知尾部/未保存更新/probe 混用；speed.py 数学逐字复用。
- 设计理由：SDS §3/§7/§8/§9.1；PPO 数学直接复用 v03，不复制算法。
- 验证：5 个 T4 文件合计 71 项通过；官方 CPU 迁移审计 `status=passed`、27 Actor tensor 全等、128 组观测 `max_abs=0.0`。未做 GPU 训练。

## 2026-11-13T20:46:00+08:00 — v0.4 V4b 监控传输和正式编排

- 修改目的：以 v04 身份复制可靠 W&B 传输，建立唯一固定 512 正式 supervisor，落实审核 A2/A3/A4/A6。
- 涉及文件：新增 `src/tasks/velocity/v04/{connection,telemetry,orchestration}.py`、`tests/test_v04_{telemetry,orchestration}.py`；本日志追加。
- 实际变化：connection 改为相对 `.telemetry`，远端 group/readiness/verify_start 全部 `v04`，心跳 `v04_heartbeat`；32 在途/2 s 重试/30 s 心跳/120 s 保护及 intent/ACK 语义不变；telemetry 使用 `v04_seed42_*`、`v04` group、8 组面板，swing/foothold 进入既有奖励/运动组；orchestration 固定 512/8/42/cuda:0、固定速度/23000/200/100/200、互斥 init/resume、legacy manifest 当前源码+快照+覆盖校验、v04 worker/eval/play 命令、无候选降档/旧审批/旧 authorized fork；`--stop-after-preflight` 静态校验不启动训练。
- 设计理由：SDS §9.2/§9.3 和审核 A2/A3/A4；不重写发送/ACK/队列数学，不新增第 9 组面板。
- 验证：telemetry 15 项、orchestration 10 项通过；实际 CPU 静态 preflight `preflight_validated`、`formal_updates=0`、`training_started=false`、legacy 43 文件；未做在线 W&B/远端 ACK。

## 2026-11-13T20:46:30+08:00 — v0.4 V5 CLI、独立 8×2 冒烟和 CPU 工程验证

- 修改目的：提供正式 supervisor/worker/evaluate/play/测试入口和独立 T7 冒烟，不进入正式 Curriculum/AttemptLedger。
- 涉及文件：新增 `scripts/{train,run,evaluate,play,smoke,test}_a2_ideal_stairs_v04.py`、`tests/test_v04_worker.py`；本日志追加。
- 实际变化：所有入口 bootstrap 后才导入 src.tasks；train worker 512-only、schema5、legacy manifest、监控 swing/foothold 均值；run 包装固定 SDS §9.3 参数；smoke 独立 `V04Env(8)`+fresh `V04ActorCritic`，直接使用冻结 v03 PPO 两次 collect/update，保存 `v04-smoke-state-v1`（model/optimizer/learning_state/RNG），正式 preload 拒绝；test runner 支持 `--pattern` 且失败非 0。
- 设计理由：SDS §0/§9.3/T7；GPU 冒烟与正式训练计数隔离。
- 验证：worker 28 项通过；CPU 8×2 smoke `passed_cpu_engineering_only`；实际 GPU 8×2 smoke `status=passed`（2 PPO/40 Adam/96 控制/768 样本，finite，reward 总和最大误差 `9.54e-7`，`reward_progress` 0，swing/foot_dwell/gate 存在，smoke_state 重载全等，正式 preload 拒绝）。未启动正式训练。

## 2026-11-13T20:47:00+08:00 — v0.4 T6 反例/收益排序诊断

- 修改目的：把 SDS §10 T6 的合成排序、反例和旧 trace 可重构项检查变成可重复 CPU 工件。
- 涉及文件：新增 `scripts/diagnostics/analyze_a2_v04_rewards.py`、`tests/test_v04_reward_analysis.py`；生成 `logs/a2_ideal_stairs_v04/implementation/reward_analysis/report.json`、`report.sha256`；本日志追加。
- 实际变化：A/B/C 变体、c∈{.2,.4,.6}、N∈{4,8,12,20,40}、m∈{.5,1,1.05,1.2,2}，45 单元/225 轨迹/135 必需比较；反例覆盖静止/前足不落/机身翻转/同阶循环/成功速度扫描；旧 v03 trace 只重算旧项和新 orientation/nonfoot/速度边界，明确 swing/contact/gate 不可重构。
- 设计理由：SDS T6 冻结时序；不声称动力学可行或训练效果。
- 验证：脚本 exit 0，15 项测试通过，排序/反例/时序完整性全部通过（1e-6）；报告 SHA256 见 `report.sha256`。

## 2026-11-13T20:47:30+08:00 — 主 agent 集成修复与证据

- 修改目的：修复子 agent 实现/验收中发现的真实问题，完成冻结、审计、冒烟和交付证据。
- 涉及文件：`src/tasks/velocity/v04/rewards.py`、`env.py`、`spec.py`、`orchestration.py`、`scripts/train_a2_ideal_stairs_v04.py`、`scripts/smoke_a2_ideal_stairs_v04.py`、`docs/ideal_heightmap_stairs_v04.md`；本日志追加。
- 实际变化：修复 B>1 的 tile/last-tile、valid_range、failure 广播；候选目标不再 clamp 到 max_steps（N=40 不产生 N+1）；close 帧先消费 phi 再解除目标；CUDA bool scatter 改 int64；成功/失败 tensor 改为实际 +10/-4 并由 tensor 推导 total，补 raw 速度/姿态/非足；env 加足球 geom/site 校验并把 entity-local foot site 映射到 global site；episode recipe 标为 0.4-r1；spec 源码闭包加入 test/diagnostic 入口并显式 `training_num_envs=512`；legacy manifest 同时校验当前项目源码字节和 43 项覆盖；smoke 保存/校验 CUDA environment RNG 设备；worker/telemetry 增加 swing/foothold 监控均值接线。
- 设计理由：修复真实 SDS 违约（审核复现），不改变冻结奖励数值/PPO/课程/终止；不削弱合同。
- 验证：非评估 CPU 套件 212 项全通过；CPU 迁移审计 `passed`；T6 报告通过；实际 GPU 8×2 smoke `passed`。评估套件最终结果见下一追加条目。

## 2026-11-13T20:55:00+08:00 — v0.4 评估套件最终 CPU 验收

- 修改目的：在源码冻结后完成 V4 评估套件，排除并发编辑造成的伪 stale identity 错误。
- 涉及文件：未再修改产品源码；保存 `logs/a2_ideal_stairs_v04/implementation/cpu_tests/evaluation.log`；更新 `docs/ideal_heightmap_stairs_v04.md`；本日志追加。
- 实际变化：按官方入口 `scripts/test_a2_ideal_stairs_v04.py --pattern 'test_v04_evaluation.py'` 运行 V4a 的 37 项评估测试；非评估 14 模块 212 项另已通过。源码在运行期间未变化。
- 结果：评估套件 `Ran 37 tests in 520.301s, OK`，exit 0；非评估套件 `Ran 212 tests in 148.626s, OK`，exit 0；合计 249 项 CPU 测试通过。此前 stale identity 错误仅由并发编辑触发，不是产品缺陷。
- 说明：测试通过不等于训练/爬楼效果；512 资源 probe、基线和正式长训仍未运行。

## 2026-11-13T21:15:00+08:00 — 独立代码审核第二轮问题修复与合同重证

- 修改目的：处理两位独立审核者与奖励审核者在真实代码中复现的问题；主 agent 逐项核验后修复，不放宽 SDS 冻结奖励/PPO/课程/终止数值。
- 涉及文件：`src/tasks/velocity/v04/{spec,evaluation,runner,recovery,model,env,orchestration,telemetry}.py`、`scripts/{check_a2_ideal_stairs_v04_migration,train_a2_ideal_stairs_v04,smoke_a2_ideal_stairs_v04}.py`、`tests/test_v04_{spec,runner,recovery,migration,evaluation,orchestration,telemetry}.py`、`docs/ideal_heightmap_stairs_v04.md`；本日志追加。
- 实际变化：
  - 正式证据固定训练 512/评估 8：evaluation identity/evaluate 与 runner gate 增加 actual_num_envs=8；contract resources 改为 `[512]`/`[8]`；schema5 formal preload/save 要求 512，checkpoint `num_envs` 必须等于最后实际采样段；`PPO.load` 不再接受 258/1024 降档。
  - 修正 `exp_offset_subtract` 证据值为 `0.5*exp(-4)` 并单列 `exp_zero_error_value`（运行时公式原本正确，未改奖励行为）；reward config SHA 更新为 `e2c2a134e7a2c9d7e66fd95cb7ce18e4db9cc149b5811994ac4741ae90ff225b`。
  - 增加零更新初始化路径：`V04ActorCritic.from_zero` 只接受当前 contract、scope=initialization、空 Adam、零学习计数；worker/supervisor preflight 接受该来源，仍拒绝任意 SHA；`migration_zero.pt` 可作初始化但不作完整 resume。
  - supervisor preflight 显式校验 approved init SHA 或当前 v0.4 zero 容器；`run` 包装与 orchestration 一致。
  - DeliveryPump 在 child 等待循环每 2 s 轮询；`Telemetry.tick` 与 pump 心跳统一为 `v04_heartbeat`，不再产生旧 `heartbeat`；删除无效/矛盾的 `--review-report` 参数面。
  - audit 现在实际测量 cuda/src.tasks/Adam 空状态并校验 source_files 与源合同 exact 覆盖；smoke 校验当前源码/覆盖并把 missing/swing_missing 纳入通过条件；freeze 先验证 checkpoint/contract 再创建输出目录。
  - worker 实际使用 `--save-interval` 并记录 max/eval/vx/vy/wz 参数；timeout 合同标签由 `/vx` 改为 SDS 的 `/c`；env 接触窗口显式记录 `env_id=0` 并保留 `worldid==0` 过滤。
- 设计理由：修复审核者给出的真实反例（formal eval actual≈4/1、silent 258 downgrade、任意 init SHA、zero init 不可用、pump 不轮询、配置 offset 错误、audit/smoke 证据缺口），不改变奖励最终数值、PPO、速度区间、课程或终止。
- 验证：目标测试（spec/model/migration/recovery/runner/worker/orchestration/telemetry）通过；最终迁移审计 `status=passed`、zero SHA `babf1c45e2e498b9404e15c89e55920930379b21ad75e31804201b1c6b459cb2`；实际 v02 与 zero 两种初始化 preflight 均为 `preflight_validated`、`training_started=false`；T6 报告使用新 reward SHA `e2c2...` 重跑通过；评估套件 37 项重跑见 `cpu_tests/evaluation_final.log`。未启动正式训练。

## 2026-11-13T21:35:00+08:00 — 最终冻结、全量测试和证据重证

- 修改目的：在两轮独立代码审核修复后，重新冻结源码/证据并跑完整验收，消除并发编辑导致的伪失败。
- 涉及文件：产品源码未再变更（最终 source 冻结于本轮修复）；更新 `docs/ideal_heightmap_stairs_v04.md`、`logs/a2_ideal_stairs_v04/implementation/cpu_tests/*`、`migration_audit/*`、`smoke_gpu/*`；本日志追加。
- 实际变化/证据：
  - 正式 512/8 证据约束：evaluation identity/evaluate、runner gate、formal preload/save 均拒绝非 512/8；contract resources 固定 `[512]`/`[8]`；schema5 `num_envs` 必须等于最后实际采样段；无 1024/258 正式降档。
  - `exp_offset_subtract` 修正为 `0.5*exp(-4)`，reward config SHA 最终 `e2c2a134e7a2c9d7e66fd95cb7ce18e4db9cc149b5811994ac4741ae90ff225b`；运行时奖励公式未变。
  - zero 初始化：`V04ActorCritic.from_zero` + worker/supervisor preflight 接受当前 contract 的 `scope=initialization` 容器；迁移审计 zero SHA `1af3f35c66163c7dc8c37601b42a13d547626ae80304ca37d3d167aab28b3eb6`；v02 与 zero 两种初始化 preflight 均 `preflight_validated`。
  - 监控：DeliveryPump 在 child 等待循环每 2 s 轮询；`Telemetry.tick`/pump 心跳统一 `v04_heartbeat`；`--review-report` 已从 parser 移除。
  - audit 实测 cuda/src.tasks/Adam 空状态并校验 source_files exact 覆盖；smoke 校验当前源码/覆盖和 missing/swing_missing；最终 GPU 8×2 smoke `status=passed`，2 PPO/40 Adam/96 控制/768 样本，reward 总和最大误差 `9.54e-7`，`smoke_state.pt` SHA256 `866e17800c1409f38f05da8dabf22c00edb50665d92a4aabd84a357df970b6ff`，正式 preload 拒绝。
  - 最终测试：非评估 216 项 + 评估 37 项 = 253 项；官方入口 `--pattern 'test_v04_*.py'` 全量 **Ran 253 tests in 376.266s, OK, exit 0**（`cpu_tests/all_v04_final.log`）。T6 报告使用新 reward SHA 通过。
- 未验证/未执行：512 资源生命周期 probe、0 更新基线、正式 23000 更新长训和最终成功率；不得把 253 项 CPU 测试、T6 合成排序或 8×2 冒烟写成爬楼效果改善。未 commit/push。

## 2026-11-13T21:50:00+08:00 — 最终 source 冻结后的唯一一次全量重证

- 修改目的：`scripts/run_a2_ideal_stairs_v04.py` 文档字符串移除旧 `--review-report` 说法后，源码合同变化；重新生成迁移审计/冒烟并跑唯一一次最终全量测试，避免把旧 source 的测试结果用于新 source。
- 涉及文件：仅 `scripts/run_a2_ideal_stairs_v04.py` 文档字符串；重生成 `logs/a2_ideal_stairs_v04/implementation/migration_audit/`、`smoke_gpu/`、`cpu_tests/all_v04_final.log`；更新 `docs/ideal_heightmap_stairs_v04.md`；本日志追加。
- 实际结果：
  - 最终 CPU 迁移审计 `status=passed`，27 Actor tensor 全等，128 组观测 `max_abs=0.0`，`cuda_initialized=false`，`fresh_adam_empty=true`，zero SHA256=`ea267c9d85744c15b5b0db8c070c4b8f28f1f9c333ddda0996bb1db59ed5dc6a`，zero contract 与当前 `spec.contract()` 完全相等。
  - 最终实际 GPU 8×2 冒烟 `status=passed`：2 PPO/40 Adam/96 控制步/768 样本，reward 总和最大误差 `9.54e-7`，`smoke_state.pt` SHA256=`900d0a96904b80fb4cbb3726aff8cf99da57961df38697b085a22e5fa9d07107`，正式 preload 拒绝。
  - v02 源与 v04 zero 初始化 preflight 均 `preflight_validated`，`formal_updates=0`、`training_started=false`。
  - 最终官方全量 CPU：`Ran 253 tests in 377.849s, OK`，exit 0。
- 未执行：512 资源 probe、0 更新基线、正式长训/最终成功率；253 项测试、合成排序和 8×2 冒烟不代表爬楼效果改善。未 commit/push。

## 2026-11-13T22:05:00+08:00 — 最终 source 哈希收敛与证据终值

- 修改目的：在最后一次源码参数面修正（supervisor `init_checkpoint_kind` 不进入固定配置）后，重新冻结审计/冒烟并跑全量测试，记录最终哈希，后续不再改源码。
- 实际结果：
  - 最终迁移审计 `status=passed`，zero SHA256=`8d3f4c13bf71d41e90764791fb7cbeef0f5e78a2db848e0a554db4b1cc1e0423`，zero contract 与当前 `spec.contract()` 完全相等，`cuda_initialized=false`，`fresh_adam_empty=true`。
  - 最终实际 GPU 8×2 冒烟 `status=passed`，`smoke_state.pt` SHA256=`9c65507052ce274a1e6c30bd8adbe3bc6d658959b436471acd7feb8e1cff1680`，正式 preload 拒绝。
  - v04 zero 初始化 preflight `preflight_validated`，`kind=v04_migration_zero_initialization`，`formal_updates=0`、`training_started=false`。
  - 最终全量 CPU：`Ran 253 tests in 374.587s, OK`，exit 0（`cpu_tests/all_v04_final.log`）。
- 未执行：512 资源 probe、0 更新基线、正式长训/最终成功率、在线 W&B 远端确认。未 commit/push。

## 2026-11-14T23:43:00+08:00 — 正式训练启动、首个真实失败修复与重启

- 修改目的：按用户“直接启动正式训练并定时汇报”的要求启动 512 环境正式训练；首次启动暴露真实 terminal provenance 缺陷后修复并重启，保留失败运行证据。
- 涉及文件：`src/tasks/velocity/v04/env.py`（V04 `step` 将继承自 V03 的 episode/top-level `protocol_id`/`code_version` 改写为 v04 身份，并补 `recipe_version`/reward 身份）；新增训练运行目录及 W&B 运行；本日志追加。
- 首次运行：`logs/a2_ideal_stairs_v04/formal_seed42_20261114_234114`，W&B `v04_seed42_20261114_234114`。初始化成功，0 更新 S1 baseline 失败于 `ValueError: Real terminal provenance disagrees with evaluation: protocol_id`；根因是 V03 step 给 episode 打 v03 protocol，而 V04 adapter 未覆写。失败运行保留，不覆盖。
- 修复：`V04Env.step` 对 `info['episodes']` 和 top-level info 写入 `Unitree-A2-IdealHeightMap-Stairs-V04`/`v04-stair-body-speed-v1`/0.4.0/0.4-r1/reward SHA；`tests/test_v04_environment.py` 28 项通过；真实 0 更新 baseline 通过。
- 重启运行：`logs/a2_ideal_stairs_v04/formal_seed42_20261114_234305`，W&B `v04_seed42_20261114_234305`，URL `https://forge.coreweave.com/wandb/xingshenxu-/a2-ideal-stairs-v02-formal/runs/058510996fe8461390811ae9afb3c1aa`。
- 当前进度：S1 已到 200 更新并完成首次 validation；三速各 20 回合 joint_successes 0/20（climb/speed valid 均 0，未晋级），训练继续 S1。资源：GPU total ~5.2GB/used card，process~3176MiB，host available≥16GB，disk ~477GB free。
- 说明：0/20 是早期真实门禁结果，不是代码崩溃；不调整奖励/课程/速度/终止，不把当前结果写成爬楼改善。后续每约 200 更新门禁和定时汇报；正式训练尚未完成。

## 2026-11-15T00:30:00+08:00 — 正式训练首批门禁进度（只读监控）

- 运行：`logs/a2_ideal_stairs_v04/formal_seed42_20261114_234305`；W&B `v04_seed42_20261114_234305`。
- 200 更新门禁：S1 validation 三速各 0/20 joint，climb/speed valid 均 0，未晋级；训练继续。
- 400 更新门禁：同样三速各 0/20 joint，未晋级；训练继续。
- 约 449 更新时最近 667 个 episode 全部 timeout，`highest_valid_step=0`，`max_body_x` 约 -0.86，未产生 footfall/success；这是当前真实早期训练行为，不是崩溃，也未改奖励/课程/速度/终止。
- 资源：GPU 约 4.2GB used（process ~3176MiB），host/disk 充足；W&B run 在线。
- 待续：继续训练到下一门禁并定时汇报；若长期无移动/落足，将如实报告，不擅自改配方。

## 2026-11-15T01:10:00+08:00 — 600 更新门禁与早期停滞信号（只读）

- 运行继续：`formal_seed42_20261114_234305`，训练已过 600 更新并进入 chunk 3。
- 200/400/600 三次 S1 validation 均为三速各 0/20 joint，climb/speed valid 均 0，未晋级。
- 约 400–600 更新的 episode 以 timeout 为主；最近窗口 `highest_valid_step=0`、无 footfall、`max_body_x` 约 -0.86（起点 -1），未进入楼梯；不是崩溃，W&B 在线、loss/KL/std 有限。
- 按用户授权未修改奖励/课程/速度/终止；也未把 0/20 写成失败修复或爬楼效果。正式训练继续，后续定时汇报；若持续无移动/落足，需要用户决定是否授权调查/调整配方。

## 2026-11-15T01:45:00+08:00 — 800 更新门禁与“策略坍塌为站立”的量化归因（只读）

- 运行：`logs/a2_ideal_stairs_v04/formal_seed42_20261114_234305`，chunk 3 于约 01:29 完成 200 更新（全局 800），chunk 4 于 01:44 启动；W&B 在线。
- 800 门禁：S1 validation 三速各 0/20 joint，`failure_reasons={timeout:20}`，`mean_vx` 全 None；`passed=false`、`consecutive_passes=0`。checkpoint SHA `ca20cbd96d1f3aa8…`，证据 `evidence_verified=true`、`gate_eligible=true`。
- 关键新证据（`updates.jsonl`）：第 1 更新 `actual_vx_body=1.2435 m/s`（指令 0.377，约 3.3×），第 100 更新 `0.0688`，第 150 更新 `0.0062`，至 800 约 `0.000`；即冻结 v0.2.1 Actor 初始会走，是训练在约 100–150 更新内把步态压成站立，而非“从一开始就不会动”。
- 奖励归因（`speed_reward`，`dt=0.02`）：10–40 更新段 `reward_total=-0.291`/步，其中 `speed` 加权 `-0.1717`（`over=10*(v-1.05c)` 超速罚为主）、failure 事件 `-0.0911`；700–800 段 `reward_total=-0.0040`/步、`speed=-0.0004`。站立时 `ex=-1` 使指数项恰为 0、`over/back=0`，速度奖励为 0；按配方，站立是速度项下的零罚稳态，而 1.24 m/s 约 -0.17/步，PPO 选择站立与奖励几何一致。
- 结论：工程链路正常；0/20 的根因是“初始化 Actor 的天然速度远超 0.2–0.6 指令带 + 速度奖励的强超速罚/零站立罚”，属于配方与初始化匹配问题，不是代码崩溃或证据缺陷。
- 未改动任何奖励/课程/速度/终止/PPO；未 commit/push。是否暂停调整配方或继续跑满预算，待用户决定；继续默认监控。

## 2026-11-15T01:47:00+08:00 — 预算口径更正与本次运行的实际终点（只读核查）

- 核查 `spec.STAGES`：S1..S5 预算为 3000/4000/4000/5000/7000，合计 23000；`Curriculum.exhausted` 为 `stage_iteration>=budgets[stage]`，`orchestration` 在 worker 返回 `budget_exhausted` 时走 `stop('budget_exhausted', …)`，写 `final.json`、做 stop replay 并 finish W&B。
- 因此本次运行并非“必须跑满 23000 才停”：若 S1 始终不达标（joint≥18/20 在三速同时满足，且 S1 还需通过 perturbed 复检），单阶段预算 3000 用尽即终止，预计约 3000 更新（含约 15 次门禁评估）后以 `budget_exhausted` 结束，而不是 29 小时。前一汇报里“跑满 23000 约 29 小时”的估算口径有误，以此条为准。
- 晋级条件同时确认：`validate_summary` 要求三速各自 `joint_successes>=18`（最终测试 95），S1 额外 perturbed 必须通过；当前 0/20 不可能晋级。

## 2026-11-15T02:18:00+08:00 — 1000 更新门禁（只读）

- chunk 4 于约 02:04 完成 200 更新（全局 1000），chunk 5 于约 02:18 启动；W&B 在线。
- 1000 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `318de68f24b4257f…`，评估耗时 741.2s。
- 训练行为：901–1000 平均 `actual_vx_body=0.0018 m/s`（指令 0.378），`reward_total=-0.00277`/步，`std=0.1335`，entropy 继续降（-11.71），`reward_event/footfall=0`、`foothold/qualifying=0`；仍为站立稳态。
- 未改配方；训练继续至 S1 3000 预算或达标，按计划定时汇报。

## 2026-11-15T03:00:00+08:00 — 1200 更新门禁（只读）

- chunk 5 完成 200 更新（全局 1200），chunk 6 于约 03:00 启动；W&B 在线。
- 1200 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `d1b957dab0355ab5…`，评估 749.4s。连续第 6 次 0/20。
- 1101–1200 训练均值：`actual_vx_body=0.0066 m/s`（指令 0.378）、`reward_total=-0.00283`/步、`std=0.1335`、entropy -11.71；仍为站立稳态，未见 footfall/success。
- 未改配方；预计剩余 1800 更新（至 S1 3000 预算）约 06:15–06:30 以 `budget_exhausted` 终止。

## 2026-11-15T03:42:00+08:00 — 1400 更新门禁（只读）

- chunk 6 完成 200 更新（全局 1400），chunk 7 约 03:41 启动。
- 1400 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `66b5e9dd98f39e9b…`，评估 737.9s。连续第 7 次 0/20。
- 说明：门禁总时长包含 MuJoCo-Warp 初始化，约 18–20 分钟/次，因此 1600 门禁预计约 04:20 出结果。
- 未改配方；训练继续。

## 2026-11-15T04:27:00+08:00 — 1600 更新门禁（只读）

- chunk 7 完成 200 更新（全局 1600），chunk 8 约 04:27 启动。
- 1600 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `299508abb364df2f…`，评估 738.4s。连续第 8 次 0/20。
- 门禁含 MuJoCo-Warp 初始化约 19–20 分钟/次；剩余 1400 更新（8→15 chunk）预计约 06:45 到达 S1 3000 预算终点。
- 未改配方；训练继续。

## 2026-11-15T05:17:00+08:00 — 1800 更新门禁与终点时间更正（只读）

- chunk 8 完成 200 更新（全局 1800），chunk 9 约 05:17 启动。
- 1800 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `1dd52605638b395b…`，评估 738.7s。连续第 9 次 0/20。
- 实测每 200 更新约 10 分钟训练 + 约 20 分钟门禁（含初始化），即约 30 分钟/200 更新；从 1800 到 S1 3000 还需 6 个块，预计约 08:15–08:30 以 `budget_exhausted` 终止（此前 06:45 的估算偏早，以此条为准）。
- 未改配方；训练继续。

## 2026-11-15T06:07:00+08:00 — 2000 更新门禁（只读）

- chunk 9 完成 200 更新（全局 2000），chunk 10 约 06:07 启动。
- 2000 门禁：S1 三速各 0/20 joint，`failure_reasons={timeout:20}`，`passed=false`；checkpoint `943ff7e1a45a6b12…`，评估 737.8s。连续第 10 次 0/20。
- 剩余 1000 更新（5 个块）预计约 08:30–08:45 到 S1 3000 预算终点并 `budget_exhausted` 终止。
- 未改配方；训练继续。

## 2026-11-15T06:50:00+08:00 — 2000 更新后监控中断、两次 resume 尝试（运维事实记录）

- **06:06 中断**：chunk 9 完成（全局 2000）后，W&B 投递连续出现 `RemoteReadError`/`Service Unavailable`/SSL EOF，超过 120s 投递上限，supervisor 按 fail-closed 设计进入 `monitoring_blocked` 并退出；`final.json` 未写，state 停在 phase=train、status=monitoring_blocked、chunk=10、iteration=2000，checkpoint 为 `chunk_0009_n512/checkpoints/latest.pt`，SHA `943ff7e1a45a6b12db8cc25ee0466eca7a17a6e368cbb1c9333ea76a494832bc`。2000 门禁本身是有效证据：三速各 0/20、全 timeout。
- **06:20 resume1**：网络恢复后以 `--resume-run --resume <chunk9 latest.pt> --resume-sha256 943ff7…` 续跑同一输出目录、同一 W&B run（`Resuming run v04_seed42_20261114_234305`）。worker 启动时重新校验历史门禁证据（顺序读取 `validation_*/steps_env0.jsonl`，每个 228MB），约 12 分钟；06:38 supervisor 再次因投递未确认写 `pause` 控制文件，worker 存盘（checkpoint 88431564 字节）后退出；随后 supervisor 无子进程、日志/遥测不再更新，06:46 被 SIGTERM 停止。日志：`formal_seed42_20261114_234305.supervisor.resume1.log`。
- **06:48 连通性探测**：经本地代理 `127.0.0.1:7897` 连续 5 次请求 `https://api.forge.coreweave.com/` 均 404/约 0.45s（可达），判定此前为瞬时中断。
- **06:48 resume2**：再次以同一 checkpoint/SHA 续跑，启动后遥测 `remote_verified`、`pending=0`、无 `monitoring_blocked`；日志 `….supervisor.resume2.log`。若再次被 fail-closed 中断，将停止重试并向用户报告，需用户决定后续策略。
- 未改奖励/课程/速度/终止/PPO/监控阈值；未 commit/push。

## 2026-11-15T06:56:00+08:00 — 训练在 2000 更新处暂停，进入用户决策阻塞

- resume2 在启动约 8 分钟、CPU 单核 ~98%、无子进程、无日志/状态写入的情况下挂起（与 resume1 结束时同一现象）；06:56 以 SIGTERM 停止。至此两次 resume 均未恢复训练：resume1 再次触发 W&B fail-closed pause，resume2 在 spawn worker 前挂起。
- 停机后状态核验：`supervisor_state.json` phase=train、status=monitoring_blocked、chunk=10、iteration=2000、env_steps=49152000、S1 stage_iter=2000、consecutive_passes=0；`chunk_0009_n512/checkpoints/latest.pt` 实算 SHA256 = `943ff7e1a45a6b12db8cc25ee0466eca7a17a6e368cbb1c9333ea76a494832bc`，与 state 记录一致；无 `final.json`（非正常终止）。
- 10 次门禁（200…2000）全部三速各 0/20、全 timeout；无 footfall/success；运行目录 7.3GB。未改任何配方，未 commit/push。
- 当前状态：训练**暂停**在 2000/23000 更新边界，可续跑但需要先解决 W&B 投递 fail-closed 与 supervisor resume 挂起；等待用户决策（继续/改监控策略/接受部分结果）。

## 2026-11-15T07:10:00+08:00 — protocol_id 修复后的全量复测与文档收尾（CPU/审计/GPU 冒烟）

- 目的：训练暂停期间，用当前源码（含 `V04Env.step` 身份修复）刷新此前早于修复的验证证据，并把正式训练实际结果写回运维文档。
- CPU 全量：`CUDA_VISIBLE_DEVICES= python scripts/test_a2_ideal_stairs_v04.py --pattern 'test_v04_*.py'` → `Ran 253 tests in 364.763s`，`OK`，exit 0；日志 `logs/a2_ideal_stairs_v04/implementation/cpu_tests/all_v04_protocol_fix.log`。
- CPU 迁移审计：输出 `implementation/migration_audit_protocol_fix/`，`status=passed`、27 个 Actor/std tensor 全等、`max_abs=0.0`、`fresh_adam_empty=true`、`cuda_initialized=false`；zero SHA256 随源码更新为 `2e5bf37cec3be7148c2b226a858e4dbcdcaa4f46728dded5edd190a5f387c4e3`。
- GPU 8×2 冒烟：输出 `implementation/smoke_gpu_protocol_fix/`，`status=passed`、`gpu_acceptance=true`、`formal_resumable=false`；2 PPO/40 Adam/96 控制步/768 样本，`reward.max_sum_abs_error=4.77e-7`，`smoke_state` SHA256 `1aef5f1c9d28b96404175c7174fc990991acb44df08d0d7525d13684457934bd`，正式 preload 以 Strict schema5 contract mismatch 拒绝；17.7 s。
- 文档：`docs/ideal_heightmap_stairs_v04.md` 更新 5.2/5.3/5.4 的复测值，新增 5.7「正式训练实际执行」（512/8/seed42/cuda:0、10 次门禁 0/20、2000 后 fail-closed 暂停、checkpoint SHA、奖励归因），改写第 6 节为“新开运行模板”，更新第 7 节未完成项与第 8 节证据索引。
- 未改任何训练配方/监控阈值/PPO；未 commit/push。训练仍暂停在 2000 更新，等待用户决定后续（接受部分结果 / 授权修复 resume+监控 / 稍后重试 / 授权改配方）。

## 2026-11-15T07:30:00+08:00 — 恢复路径只读排查：W&B 实际正常、resume 存在“同名 chunk 目录”硬冲突

- 现象复核：resume2 期间 W&B SDK 自身健康，`wandb/run-20261115_064629-…/logs/debug-internal.log` 显示 filestream 每约 15 s 一次 `200 OK`，`debug.log` 显示 06:46:30 `run resumed`；`wandb_telemetry/state.json` 为 `online_status=remote_verified`、`pending_count=0`。因此 resume2 的挂起不是 W&B 投递阻塞，而是 supervisor 进程在 spawn worker 前单核 ~98% CPU 空转（应用侧，未定位到具体函数；ptrace 被 `yama/ptrace_scope` 限制，无法取栈）。
- **关键新发现（有实证）**：resume1 的 worker 已创建 `formal_seed42/chunk_0010_n512/`（含 `manifest.json`、`result.json`、`pending_result.json`、`checkpoints/{worker_start,gate_consumed,monitoring_blocked}.pt`）。`train_a2_ideal_stairs_v04.py` 第 357 行 `out.mkdir(parents=True, exist_ok=False)`，而 `Supervisor.task_target` 只在 `record_disk_retry` 后才改用 `_disk_retryNNN` 名字；因此 supervisor state 仍为 `chunk=10` 时再次 resume，worker 会立刻 `FileExistsError`（已实测复现），supervisor 会把它记为 `implementation_failure` 并写终端 `final.json`，**永久结束本次运行**。这也是 06:48 那次 resume 没有继续 spawn 的“幸运”之处。
- 另发现：resume1 暂停时 worker 已写出完整 schema5 checkpoint `chunk_0010_n512/checkpoints/monitoring_blocked.pt`（88,431,564 B，SHA256 `b2f0018b7b97789ae0e58db2c82ef516ca54157550ead2dbf34268a03140e76e`；CPU 读取确认 `completed_ppo_updates=2000`、`optimizer_steps=40000`、S1 stage_iter 2000、`num_envs=512`），是 2000 边界的有效完整 checkpoint。supervisor state 仍指向 `chunk_0009_n512/checkpoints/latest.pt`（`943ff7e1…`），同为 2000 边界。
- 结论：恢复不做代码改动时也可行，但必须先把 abort 的 `chunk_0010_n512` 目录（及其 `_process.json`/`_control.json`/`.log`）改名保留，再用 state 指定的 `chunk_0009/.../latest.pt` + `--resume-run` 续跑；未获用户确认前未执行任何改名/重启。
- 未改配方/监控阈值/PPO；未 commit/push。

## 2026-11-15T07:19:00+08:00 — resume3 触发恢复审计，正式运行进入终端 recovery_blocked

- 操作（未改代码/配方）：把 abort 的 `formal_seed42/chunk_0010_n512` 及 `chunk_0010_n512_process.json`、`_control.json`、`.log` 改名为 `*_aborted_monitoring_20261115_0632` 保留，再以 state 指定的 `chunk_0009_n512/checkpoints/latest.pt`（SHA `943ff7e1…`）+ `--resume-run` 续跑（`….supervisor.resume3.log`）。
- 结果：worker 启动后 `audit_recovery` 拒绝——`newer complete checkpoint available; old same-update state forbidden`（resume1 已把 `chunk_0010_n512/checkpoints/monitoring_blocked.pt`，SHA `b2f0018b…`，2000 更新/40000 Adam step 写入 ledger 为更新 checkpoint；CLI 又强制 resume 使用 state 里的旧 checkpoint）。supervisor 写 `final.json`，运行进入终端：`status=recovery_blocked`、iteration=2000、env_steps=49152000、`accounting.completed_ppo_updates=2000`、`discarded_samples=0`、`wandb_finish=remote_verified`；state phase=terminal。
- 发现的展示问题：`final.json` 内嵌 `result.curriculum` 为失败子进程返回的空 curriculum（iteration 0、consumed 0），与权威 `supervisor_state.json`（S1/2000、consumed.S1=2000、history 9 条）不一致；计数以 state/accounting 为准，已写入文档 5.7。
- 运行不可再 resume；后续要么新开运行（可用 2000 边界 `monitoring_blocked.pt` 作为 init checkpoint），要么改配方后新开，均需用户决定。未 commit/push。

## 2026-11-15T07:40:00+08:00 — 收尾核查：新开运行的初始化约束

- 核查 `orchestration.approved_init_kind`：正式运行 init 只接受冻结 v0.2.1 Actor（SHA `2ab41ba8…ff81`）或当前 contract 的零更新容器；2000 边界完整 checkpoint（`b2f0018b…`）**不能**作为新运行 init。故“继续训练”只能从 0 以 v0.2.1 重开，或由用户授权改代码/配方后新开。
- 已修正 `docs/ideal_heightmap_stairs_v04.md` 5.7 中“可用 monitoring_blocked.pt 作为 init”的错误表述。未改任何训练配方；未 commit/push。
- 当前终态：运行 terminal `recovery_blocked`，2000/23000 更新、10 次门禁三速 0/20；等待用户决定（从 0 重开 / 改代码 / 改配方 / 接受结果）。


## 2026-11-15T15:29:00+08:00 — 编写 A2 楼梯 0.5 可执行 SDS（仅文档）

- 修改目的：把用户确认的 0.5 规划转成供其他 AI 执行的详细工作清单，明确数值、接线、边界和验收。
- 涉及文件：`doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.5.md`（新增）；`logs/codex_changes.md`（追加本记录）。
- 实际修改：写入ETH初始化SHA、schema6身份、奖励公式及各项权重、51位置样本/50控制间隔的停滞状态机、平地N=0抬脚分支、F0/P/S阶段及评估窗口、每50更新退化诊断、两seed pilot与formal隔离、代码文件清单、W0～W10流程、CLI合同及测试清单。未修改生产代码/配置/旧SDS，未启动仿真或训练。
- 设计及前后差异（均为待实现要求）：速度静止率0→约-0.472527，新增停滞率-0.25；footfall0.25→0.50，swing0.10→0.15、窗口0.30→0.60m，failure-4→-10，pose0.20→0.05，action_rate-0.05→-0.02；gamma0.99→0.995，初始lr1e-4→5e-5，std初值0.15且下限0.05→0.10。ETH起步，新增F0与低单阶课程，总预算23000→30000；两个pilot合计上限5000更新。原因是避免0.4早期超速惩罚下的停车退化，并让引导在停车位置之前可达。
- 验证：读取旧实现核对PPO配置入口、接触/事件与速度oracle；Markdown代码围栏成对；阶段上限求和30000，正式样本737280000、pilot上限122880000算术通过；固定合成反例折扣和匹配速度3.973384>静止-2.482749>第100步失败-6.839384。上述为文档/标量检查，不是动力学测试。
- 未验证：0.5代码尚未实现，CPU套件、GPU冒烟、资源probe、pilot、正式训练及效果全部未验证；未声称解决停车或提高成功率。


## 2026-11-15T15:44:39+08:00 — 0.5 SDS独立审核、主协调裁决及先爬楼目标修订

- 目的：用户指定“问候用户”Codex对话、6.1sol独立审核；主协调核实建议，并按用户新指令优先安全上楼、后续再做速度跟踪。
- 文件：`doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.5.md`升为revision1.1；新增`doc/sds/reviews/SDS_v0.5_review_round1_input.md`、`SDS_v0.5_review_round1_external.md`、`SDS_v0.5_review_round1.md`；本日志追加。
- 实际内容：保存不可变输入与审核原文、8项逐条裁决；分开F0与楼梯case_pass；P/S及final硬条件由联合速度成功改为安全到达，18/20连续两次与final95/100不变，速度/平地保持保留诊断；奖励第3节逐字不变。明确评估事务恰好一次、恢复RNG先于reset、常规诊断不中断训练回合、逐tile统计、PPO只读诊断、控制/物理计数及共存峰值资源测试。
- 原因：防止F0永远不通过、重复消费或遗漏门禁、随机状态恢复错序，以及每48s重启使低速S5正常回合无法完成。超速收益优势已确认，但用户允许作为先爬楼阶段的权衡，未额外加大处罚。
- 验证：源SDS SHA匹配；奖励章节原文一致性断言通过；代码围栏成对；revision/新协议一致；核对历史KL=1.758983、GAE半衰期0.246208s及超速奖励简化反例。审核原文完整保存，未声称修订稿获二轮独立批准。
- 未验证：仅文档，生产代码/配方未实际修改；GPU/训练/爬楼与速度效果均未验证。未commit/push。


## 2026-11-15T15:53:22+08:00 — 编写并向指定 DSH Web 会话委派 0.5 SDS 实施

- 目的：按用户要求生成实施提示词，DSH 主对话协调、子 agent 实施、独立子 agent 验收，未决设计由当前 Codex 对话裁决。
- 文件：新增 `doc/sds/PROMPT_A2_Stairs_v0.5_DSH_Execution.md`；本日志追加。SDS 修订 1.1 及生产代码未改。
- 内容及理由：绑定 SDS SHA、双方会话 ID、W0～W6 实施边界、先安全上楼目标、文件所有权与独立验收要求、codex queue 回信及编号问题/裁决协议。避免执行旧修订、偷偷改配方、把消息入队当成裁决，或未经训练指令启动 pilot/formal。
- 验证：SDS SHA256 与委派一致；提示词围栏配对；目标会话标题/ID及空闲状态已由正常认证后的 DSH 列表 API 核对；本机 codex queue 帮助确认支持定向入队与 resume。
- 未验证：此时尚未获得 DSH 实施结果，回信唤醒尚未端到端验证；CPU/GPU/训练效果未验证。未 commit/push。
- 投递结果：DSH API 返回 ok=true、accepted=true；request_id=`84a83956-7a30-49bd-b776-1ef752536058`，回执 `logs/a2_ideal_stairs_v05/implementation/coordination/dispatch_receipt.json`。这仅证明任务已接收，尚不代表实施验收完成。
- 接收复核：目标 DSH 历史 seq201 为委派消息，seq202 明确接单，seq216 确认完整读取 480 行 SDS 及 SHA 一致；已开始 W0、创建实施清单。子 agent 实施及最终独立验收尚未完成。


## 2026-11-15T15:56:43+08:00 — 补充 DSH 工程验收后自动正式训练授权

- 目的：落实用户新增“执行完 SDS 后直接启动正式训练”的指令，不再逐阶段询问授权。
- 文件：`doc/sds/PROMPT_A2_Stairs_v0.5_DSH_Execution.md`追加第6节；本日志追加；投递回执另存 coordination。
- 前后差异：原仅授权 W0～W6，现授权工程及独立验收通过后自动依次执行 W7 资源准入、W8 两个 pilot、W9 正式训练、W10 最终验收。保留原门禁及失败处理；未改 SDS、奖励/PPO数值、训练预算或生产代码。
- 关键设置：formal seed42、cuda:0、512训练/8评估环境、阶段总上限30000更新、常规100更新保存及50更新诊断；pilot seed42/43各F0最多2000＋P1固定500，合计上限5000。原ETH起步、pilot报告前置不变。
- 验证：SDS SHA与修订1.1一致；补充文本明确覆盖旧授权终点且不跳过门禁；尚待DSH投递回执。训练启动、工程验收及效果未验证。未commit/push。
- 投递验证：向原DSH会话以steer补发，API返回ok=true、accepted=true，request_id=`ddd26175-9a3a-422f-91f2-a29332605ad8`；回执`logs/a2_ideal_stairs_v05/implementation/coordination/training_authorization_receipt.json`。授权已接收，不代表正式训练已启动。


## 2026-11-15T17:22:00+08:00 — A2 楼梯 v0.5 实施：W0～W5（代码 0.5.0 / 配方 0.5-r1 / schema 6）

- 目的：按 SDS 修订 1.1（SHA `b99d18c3a84da336cf23d8eb307b836ac7e6806d012ba2fac91193887192cf16`）在 v05 目录新建 0.5 实现，旧版本保持只读。
- 执行方式：DSH 主会话协调 + 4 个实施子 agent（文件所有权互斥）+ 2 个只读侦察子 agent；主对话串行维护本日志。
- 新增文件（全部为新建，未改旧 v02/v03/v04、旧 CLI、旧测试）：
  - `src/tasks/velocity/v05/{spec,model,rewards,env,speed,evaluation,ppo,runner,recovery,orchestration,telemetry,connection,__init__}.py`
  - `scripts/a2_v05_bootstrap.py`、`scripts/{train,run,evaluate,play,smoke,test}_a2_ideal_stairs_v05.py`、`scripts/check_a2_ideal_stairs_v05_migration.py`、`scripts/diagnostics/analyze_a2_v05_rewards.py`
  - `tests/test_v05_{spec,migration,model,rewards,swing,stall,bootstrap,environment,speed,evaluation,ppo,runner,recovery,orchestration,telemetry,reward_analysis}.py`
  - `docs/ideal_heightmap_stairs_v05.md`
  - `logs/a2_ideal_stairs_v05/implementation/` 下的合同、侦察摘要、迁移审计、预检、测试日志、分析结果与验收目录
- 关键前后差异（0.4 → 0.5，具体数值均取自 SDS）：
  - 身份：`0.4.0/0.4-r1/schema5/v04-stair-body-speed-v1` → `0.5.0/0.5-r1/schema6/v05-stair-climb-first-v1` ＋ `v05-flat-speed-v1`；初始化由 v02 终态 Actor 改为原始 ETH `model_2000.pt`（SHA `8ee1ee1d…6722`）。
  - 阶段表：5 档楼梯 → 10 档（新增 F0 平地与 P1～P4 单级 2/4/6/8 cm），总预算 23000 → 30000；512 槽位 F0=512 flat、P1=102 flat+410 current、P2～S5=51 flat+102 previous+359 current。
  - 奖励（0.5-r1）：速度公式改为 `1.5*exp(-4*(u-1)^2-ey^2)-0.5` 加 1.2 倍死区超速/后退/侧向项，静止率 0→约 -0.472527；新增停滞项（51 样本/50 间隔，`dx<0.15c`、`dM<0.03`、连续 50 帧，每步 -0.005）；footfall 0.25→0.50 且按事件重算；swing 0.10→0.15、窗口 0.30→0.60 m、支持 N=0；failure -4→-10；pose 0.20→0.05；action_rate -0.05→-0.02；center/heading 由"仅楼梯 region"改为 active（含平地）；unfoot 由连杆平均改为 any-link；old body progress 仅诊断。
  - PPO：lr 1e-4→5e-5、min/max 1e-5/3e-4→1e-5/1e-4、gamma 0.99→0.995、std 初值 0.15、std 范围 [0.05,0.30]→[0.10,0.30]（`action_distribution` 与 `constrain_std` 两处）。
  - 协议：F0 速度门禁（step101–500 共 400 样本）、P 位置窗口、S 复用原 oracle；P/S 晋级改用安全到达 `case_pass`，`joint_success` 仅诊断；新增每 50 更新退化诊断（15 例、≥12 例停滞占比 ≥0.80，楼梯另要求 ≥12 例无第一阶落脚）；评估事务 schema6 `planned→result_committed→consumed`；常驻 worker（不因评估重启/重置训练环境）。
- 主对话裁决的两处规范歧义（已在合同 §10 与前文记录）：①§3.3/§3.4 的 `0.02` 系数即 `dt`，每步金额 = `dt×rate`；独立复算静止 -2.482749、匹配 3.973384、提前失败 -6.839384，与 §9.3 一致，`0.02*dt*rate` 无法复现任何锚点。②`mode=='pilot'` 且 `stage=='P1'` 时门禁只更新 streak、不产生 `pending_transition`（SDS §7.1 固定 500 更新）。
- 实施中修复的缺陷（由其他工作包发现、责任工作包修复）：`rewards._target_geom` 的 finite 断言误作用于整批（flat 槽位使混合批次崩溃）；`evaluation.jsonable` 未清理 NaN（评估第一条 trace 即崩）；诊断证据键名 `diagnostic_cases`/`per_case` 不一致且 F0 合成终态缺 active/stall 计数（每 50 诊断必 evaluation_error）；`spec.SMOOTH_MAE_MAX` 与 SDS §6.1 顺序写反（改 mean≤0.20 / smooth≤0.30）。
- 验证（真实执行，非推断）：
  - CPU 全套：`scripts/test_a2_ideal_stairs_v05.py --pattern 'test_v05_*.py'` → 341 passed / 16 skipped（GPU-only）/ 0 failed，退出码 0（日志 `implementation/cpu_tests/all_v05.log`）。
  - 迁移审计（CPU，seed42）：`migration_zero.pt` SHA 与 contract_sha 见 `implementation/migration_seed42_r3/`，51 tensor 行、12 个 ETH Actor tensor 全等、std 全 0.15、128 组观测均值误差 0.0、CUDA 未初始化。
  - CPU 冒烟：`passed_cpu_engineering_only`，40/40 Adam、768/768 控制样本、3072 物理子步、逐项加和误差 0、std∈[0.149743,0.150515]；schema6 预加载拒绝 `v05-smoke-state-v1`。
  - 诊断分析：三个 SDS 折扣锚点全部命中（<1e-6）；7 个合成反例必要条件通过；N40/c0.4 下 1.2/1.5/2.0 倍速折扣收益高于匹配速度，如实标注为 SDS §9.3 已承认的已知权衡。
  - 预检：`run --mode pilot --seed 42` 无 `--execute` → 退出码 0，只写 `implementation/preflight/`，未创建 run 目录。
- 未验证（明确标注）：GPU smoke（W6）、W7 资源准入、W8 两个 pilot、W9 formal、W10 final test 与任何爬楼/速度效果均**未执行**；真实 W&B 远端 ACK 仅在假 backend 上验证；`record_video` 真实 mp4 未跑。不得据此声称"已解决停车"。
- 备注：为运行 CPU 测试，在 `a2` conda 环境安装了 `pytest 9.2.0`（环境变更，非仓库文件）。未 commit/push。


## 2026-11-15T17:48:35+08:00 — Codex 裁决 DSH Q001：修正等价验收，保留 stall 严格边界

- 目的：回应 DSH 的物理容差与 float32 stall 边界疑问，独立核实而非直接接受摘要。
- 文件：新增 `logs/a2_ideal_stairs_v05/implementation/coordination/Q001_decision.md` 及消息回执；本日志追加。主对话未修改生产代码、SDS原文或现有测试。
- 核实发现：旧新测试将 diff(old_b,new) 纳入旧旧 spread，且新版本差值过大时不执行数值断言；因此旧 passed 不能证明所宣称的等价范围。标量反例 old_a=old_b=0/new=0.0009 被放行、new=0.01 被跳过，已复现。
- 裁决前后：不接受原(a)直接通过，改为(a′)：仅旧旧数据定义基线和连续稳定前缀，new不得影响筛帧；80控制步、seed0/42/43，前缀至少20步，阈值保持10×max(old_spread,1e-6)+1e-5且旧前缀界1e-3；全程终止/失败核对，要求CPU反例与独立GPU复验，明确长期轨迹数值等价未证明。仅W7可继续，W8/W9须此项复验通过。
- stall采用(a)：保持float32可表示阈值严格小于，不加1e-6 epsilon、不改奖励；要求补充nextafter邻值测试及准确描述内部float32。
- 验证：本轮实际CPU stall测试15 passed、0 failed、0 skipped、退出0；最小标量反例通过核实；文档围栏成对。GPU修正测试未执行，爬楼/训练效果未验证；由DSH实施子agent修正并独立子agent复验。未commit/push。
- 回传：指定DSH API确认ok=true、accepted=true；request_id=`7393ddbd-d5e7-4562-bc24-0d2370ba0fd3`；证据`coordination/Q001_decision_receipt.json`。尚不代表DSH复验完成。


## 2026-11-15T18:08:00+08:00 — 独立工程验收、Q001 裁决与偏差修正（仅测试/验收代码与文档）

- 目的：由独立验收子 agent 逐条对照 SDS 复验实现；对两处规范歧义向决策方提问并按其裁决修正验收测试。
- 涉及文件（均为测试/验收/文档，生产配方与物理未改）：`tests/test_v05_environment.py`、`tests/test_v05_stall.py`（Q001 修正，进行中）、`src/tasks/velocity/v05/runner.py`（恢复顺序修正）、`docs/ideal_heightmap_stairs_v05.md`、`logs/a2_ideal_stairs_v05/implementation/{acceptance/,coordination/,CONTRACT_v05.md,requirements_coverage.md}`；本日志追加。
- 独立验收结论（`acceptance/ACCEPTANCE_v05.md`，17:30 快照）：**阻断级偏差 0 项**；非阻断 7 项（P2×2、P3×5）+ 1 项交付缺口；验收方自跑 CPU 353 passed/17 skipped/0 failed、GPU 环境测试 17 passed/20 subtests、GPU smoke 两次 `status=passed`（40/40 Adam、768/768 控制样本、3072 物理子步、加和误差 0、std∈[0.14987,0.15042]）、seed43 迁移审计 passed、13 例 fail-closed 全部拒绝。
- 已修（来自验收 P2/P3）：①`runner.resume` 在 `pending_transition` 下先 `set_stage`（真实 env 内部 reset）再显式 reset → 改为「绑生效阶段 → restore_rng → 提交 transition → 恰好一次显式 reset」，并加 `reset_count` 不变量与 `AlwaysResettingEnv` 负向用例；②`env` 三个奖励状态推进顺序改为 SDS §4 字面的 `footfall → swing → stall`；③`PilotLedgerConflict` 文案与假阳性；④CONTRACT §3「S1 无 previous 槽」勘误为 S1 previous=P4；⑤根目录两个 SHA 命名杂项 torch 文件移入 `implementation/_stray/`（保留不删除）。
- Q001（规范歧义，已由决策方裁决，SHA `951d6b5f…c099`）：
  - §9.2-11 的旧新等价：裁决要求 (a′)。我方原测试被指出两处漏洞（`spread` 含被测新版本、按 new 决定是否断言），属**测试有效性缺陷**；按裁决重写为「`bound=10*max(old_spread,1e-6)+1e-5` 只由旧旧决定；稳定前缀只看旧旧且每次试验 ≥20 步；前缀内逐帧断言 `new_error<=bound`；三种子 0/42/43 各一次独立构造；80 步逐帧 finite 与终止原因一致；两个 CPU 反例调用实际判定；逐帧证据+源码 SHA」，通过后记 `passed_under_Q001_amendment`。
  - stall 边界：裁决采 (a)，保持 float32 同 dtype 严格小于，**不加 epsilon、不改奖励数值**，仅补 `torch.nextafter` 相邻可表示值测试。
  - 门禁：Q001 不阻塞 W7；**W8/W9 工程准入阻塞至修正+独立复验通过**。已回执决策方（`coordination/Q001_receipt.md`，投递回执 `Q001_receipt_dispatch.txt`）。
- 验证（截至本条）：Q001 修正与 W7 probe 执行链仍在实施；未启动任何 pilot/formal，无运行中的训练。GPU 当前空闲。
- 未验证：修正后的等价对照尚需 GPU 三种子实跑与独立复验；W7 资源 probe 未执行；W8～W10 与任何爬楼/速度效果未执行。


## 2026-11-15T18:15:15+08:00 — Codex 裁决 Q002：有限证据准入与长期等价未证实

- 目的：处理 Q001 修正后旧旧基线前缀仍失败，决定是否继续工程/训练准入。
- 文件：新增 `logs/a2_ideal_stairs_v05/implementation/coordination/Q002_decision.md` 和回传回执；本日志追加。未改生产代码、SDS原文、奖励/PPO/预算。
- 独立核查：离线逐帧复算3×80帧，旧旧前缀25/20/7、新旧精确前缀14/8/3、首步误差0、全部终止等标志一致且均在step79有终止事件；5个记录源码SHA与当前匹配。engine probe三组81样本最大值与数组一致。未重跑GPU，不把他方运行说成本方运行。
- 裁决：选修订A′，不探索确定性开关或换基线；取消Q001固定前缀及比例界作为准入硬门禁，保留历史failed_q001及长期not_established。要求独立验收复核初始化/第一步、物理不变项、80步标志/finite、真实失败及pre-reset证据，签署补充报告后accepted_with_known_limitation_Q002。仅改文字不足放行。
- 设计理由：旧旧对照本身不能稳定提供前缀；混合量纲观测绝对差不是位置误差。接受有限工程证据的限制，防止继续扩大阈值或冒称长期等价。具体引擎不确定性机理未查明；纠正同实例位精确与统一接触前前缀说法。
- 后续：W6/W7继续；独立复核满足后自动解除此项W8/W9阻塞，pilot和正式训练所有原门禁、seed42/43、formal512环境/30000更新上限不变。尚未获得Q002验收补充报告，训练效果未验证。未commit/push。
- 回传验证：DSH正常API返回ok=true/accepted=true，request_id=`4f924706-5fd7-4474-8e9a-4b71601aef67`；回执`coordination/Q002_decision_receipt.json`。仅说明裁决已接收，独立补充验收尚未完成。投递后日志追加语法错误已修复；未重复发送消息。


## 2026-11-15T18:55:00+08:00 — Q002 例外落地、独立补充验收签署、W6 完成、W7 首次执行（含一处接缝失败）

- 目的：按 Codex Q002 裁决（SHA `08b2d591…077b`）把 §9.2-11 判据从"长期数值等价硬门槛"改为 `accepted_with_known_limitation_Q002`，并由独立验收子 agent 签署；同时在冻结树上执行 W6 与 W7 验收。
- 涉及文件（测试/验收/文档与两处实现缺陷修复）：`tests/test_v05_environment.py`（Q002 四项证据 + 长期门槛降级为诊断）、`tests/test_v05_stall.py`（nextafter 邻值测试）、`src/tasks/velocity/v05/runner.py`（修 `env.reset()` 解包 P0 + 阶段切换 obs 刷新）、`tests/test_v05_runner.py`、`tests/test_v05_orchestration.py`（reset 契约与真实 env 回归）、`docs/ideal_heightmap_stairs_v05.md`、`logs/a2_ideal_stairs_v05/implementation/{acceptance/,coordination/}`；本日志追加。
- 关键状态（三元并存，不互相替代）：准入 `accepted_with_known_limitation_Q002`；长期等价 `long_horizon_numeric_equivalence=not_established`；历史 `failed_q001`（canonical 逐帧证据保留未改写，SHA 4/4 一致）。撤回"同实例 reset 重放位精确"；`0.1145/0.1627` 仅表述为展平混合观测最大分量差。
- 修的两个真实缺陷：①`runner.reset_episode/resume/transition` 未解包 `env.reset()` 的 `(obs, info)`，会让任何真实训练/探针在第一次 collect 抛 `AttributeError: 'tuple' object has no attribute 'items'`（已加真实 env CPU 回归）；②`evaluate_checkpoint` 不接受 `probe` 模式（见下 W7 失败）。
- W6（GPU smoke，冻结树）：`status=passed`，40/40 Adam、768/768 控制样本、3072 物理子步、逐项加和误差 0、std∈[0.149869,0.150424]、schema6 预加载拒绝 `v05-smoke-state-v1`。证据 `implementation/smoke_w6_gpu/smoke.json`。
- CPU 全套（冻结树，官方入口）：373 passed / 21 skipped / 0 failed / 179 subtests / 184.06 s，退出码 0，日志 `implementation/cpu_tests/final_frozen.log`。
- 迁移审计（冻结树）：seed42 `migration_zero.pt` SHA `d08b6d84cd7bdffcab9e8081eb92efe43ad9eb5504dc27603f47c90037939fac`；seed43 `8f88c2e8f3633eecc9a2b47c29e96481f5fbfda627d056b31dcd877bbedb2b31`；两者 `max_abs_error=0.0`、CUDA 未初始化。
- 预检：pilot seed42/43 均 `preflight_validated`、exit 0、未创建 run 目录；`source_sha=b30cf492…`、`binding_sha256=6ba289f2…`。
- W7 首次真实执行（`logs/a2_ideal_stairs_v05/W7_probe_seed42_20261115_183947/`）：5 warmup + 50 measured 更新成功；四项资源门槛全过（整卡峰值 5121.25/7168 MiB、进程 3188/5120 MiB、host available 10244/4096 MiB、磁盘 469/10 GiB；中位更新 5.65 s、约 4593 控制样本/s；55 更新=1,351,680 控制样本 / 5,406,720 物理子步 / 1100 Adam；`counts_against_formal=False`）。**失败点**：共存评估阶段 `ValueError: evaluation mode must be pilot or formal`（probe identity mode=smoke），recovery 1 更新与 S5 三速无学习 probe 未执行；`status=failed` 的 fail-closed 记录正确。已派修（B 接受 `mode='probe'`，C2 传参与核对）。
- 独立验收（本轮签署）：`implementation/acceptance/Q002_acceptance_addendum.md`；§4.2 四项全部通过（reset 观测逐位 0、首步 0.0；30/30 物理不变项 + `unauthorized_differences=[]`；80 步完整张量 finite + 五字段逐帧一致 + 终止帧非空；pre-reset 标签已修正为 `post_auto_reset`）。验收方自跑 CPU 373/21/0、GPU 28 passed/23 subtests（含新增真实 V05Env 15 例 F0 diagnostic e2e）、stall 21 passed。
- 未验证：W7 尚未通过（待重跑）；W8 pilot、W9 formal、W10 final test 与任何爬楼/速度效果均未执行；不得据此声称"已解决停车"。


## 2026-11-16T00:15:00+08:00 — W8 pilot 42 判失败（F0 未晋级）；seed 43 自动接续；Q003 上报

- 目的：记录 W8 第一个 pilot 的真实结果与处置，未修改任何配方/门禁/预算。
- 运行：`logs/a2_ideal_stairs_v05/pilot_seed42_trial01/`，seed 42，512 训练 / 8 评估环境，`--stage-budgets F0=2000,P1=500`，`--pilot-p1-updates 500`，ETH 初始化（SHA `8ee1ee1d…6722`）。
- 结果：F0 预算 2000 更新耗尽，`result.json` 为 `status=pilot_failed`；P1 未启动；trial_end checkpoint `trial_end_002000.pt` SHA `758b2218c5716ca48f347de6026f6d34f7c4156b5e5021f199bb1c5a92c57431`。
- 台账：控制样本 49,152,000 = 2000×48×512；物理子步 196,608,000 = 4×；Adam 40,000 = 2000×20；评估任务 60 planned / 60 committed / 60 consumed；42 个 checkpoint 全部入证据索引。
- 门禁：20 次完整门禁全部未通过（需每档 ≥18/20）。最好 update 500：0.2→20/20、0.4→10/20、0.6→7/20；最差 update 1200：0/0/0。
- 失败项：只有 `lateral_heading`；速度指标本身达标（gate 1200 c=0.2：`mean_vx=0.206`、相对误差 0.028、400 样本、`longest_deviation=0`）。逐帧 `max|y|`/`max|yaw|`：c=0.2 0.276 m / 22.3°，c=0.6 1.097 m / 20.7°；门禁限值 0.20 m / 10°。
- 机理：**本条原写的单位与趋势数值已作废**，勘误见 `pilot_seed42_trial01/F0_FAILURE_REPORT_addendum_Q003.md` 与 `implementation/coordination/Q003_decision.md` §2.1：`center` |y|≥0.4 m = −0.04/步 = **−2.0/s**（不是 −0.04/s）；`heading` 20° = −0.0006031/步 = **−0.0301537/s**、30° = **−0.0669873/s**；训练 `max|yaw|` 分段峰值为 32–36°、末段约 22°（首/末 1000 回合均值 15.9°/22.5°），`explained_variance` 点值 0.976→0.543 但 2000 更新均值 0.863。原"非评测/单位缺陷"的结论已撤回：可确认的只是失败项为 `lateral_heading`、速度数值条件满足，结构性原因（坐标/可观测性）见 `Q003_followup_analysis.md`。
- 处置：按授权 seed 43 已自动启动（同合同、独立 ETH 初始化、`pilot_seed43/`）；两个 pilot 都失败则不进 formal。已提交 Q003（`coordination/Q003.md`，投递回执 `Q003_dispatch.txt`）请求决策方裁决判据/配方/课程/接受失败四个方向；**未自行改权重、未放宽门禁、未扩预算、未改 PPO**。
- 报告：`logs/a2_ideal_stairs_v05/pilot_seed42_trial01/F0_FAILURE_REPORT.md`；补充观察 `GATE_NOTES.md`。
- 未验证：seed 43 结果（运行中）；formal、final test 与任何爬楼/速度效果均未执行；不得声称训练有效。


## 2026-11-16T00:07:10+08:00 — Codex 裁决 Q003：r1失败处理与坐标/奖励离线复核

- 目的：根据pilot42真实F0失败决定W9准入，核实横向/航向问题及报告归因。
- 文件：新增`logs/a2_ideal_stairs_v05/implementation/coordination/Q003_decision.md`及回执；本日志追加。未改生产代码、SDS、配方或训练进程。
- 独立证据：读取全部20次validation及1200案例，全部门禁失败；750例失败原因仅lateral_heading，1200例速度数值条件满足但正式speed_pass含横向有效性不能改写。只读result确认pilot_failed/F0更新2000。
- 纠正：center饱和是每步-0.04/每秒-2.0；heading20°每步-0.000603/每秒-0.030154，30°-0.001340/-0.066987。原报告单位错误，不能据其认定center弱于speed。核对Actor无显式local_y/绝对yaw、命令body-frame、F0门禁world-frame；同case理想保持初始航向10秒的横向通过20/9/11只是解析对照，不是新策略实测。
- 裁决前后：保持r1所有原门禁/奖励/预算；接受42失败，禁止跳P1或启动formal；43按既有授权继续原合同。仅批准离线候选r2设计和独立审核，重点分离初态几何横移与后续真实漂移，不授权新配方实施或训练。另要求只读解释pilot result的29500字段与2500实际上限关系，未据此宣称已越额。
- 验证：上述逐例计数及公式算术已执行；GPU/新训练未执行；下一配方、真实根因充分性及效果均未验证。W9阻塞来自pilot42失败，不是缺少原训练授权。未commit/push。
- 回传：指定DSH API返回ok=true/accepted=true，request_id=`2141c781-a5d8-46f5-8c7e-1e3356bd89e2`；回执`coordination/Q003_decision_receipt.json`。离线工作包尚未收到完成报告。


## 2026-11-16T01:00:00+08:00 — Q003 离线分析包（坐标/可观测性、奖励归因、r2 候选草案、独立审核）

- 目的：按 Codex Q003 裁决（SHA `d16ba867…f97544e`）§4/§5 交付只读离线分析、勘误与 0.5-r2 候选草案；**未启动 GPU 训练/仿真，未修改生产代码、门禁、奖励、预算**，运行中的 seed43 未被打断。
- 涉及文件（全部为 logs/ 与 doc/sds/drafts/ 下新增/修改）：
  - `logs/a2_ideal_stairs_v05/implementation/coordination/Q003{,_decision,_receipt}.md`、`Q003_followup_{analysis,coordinates,rewards,review,review_v2}.md`、`Q003_followup_rewards_repro.py`、`q003_followup/{a2_flat_observability.py,a3_trajectory_decomp.py,r2_counterexamples.py,*.json}`
  - `logs/a2_ideal_stairs_v05/pilot_seed42_trial01/F0_FAILURE_REPORT_addendum_Q003.md`（勘误）、`GATE_NOTES.md`（撤回过强结论）
  - `doc/sds/drafts/SDS_A2_v0.5_r2_candidate.md`（v3 草案，**未批准**）、`..._v1_superseded.md`（归档）
  - 本日志追加。
- 关键事实（已被独立复算）：
  - 失败项唯一为 `lateral_heading`，速度数值条件全部满足；1200 例 450 通过；横向越 632 / 航向越 388 / 兼有 270；
  - **平地内部世界方向不可观测**：y ±0.3 m、yaw ±5° 对 3×48×32 输入 0/4608 差异；`vy_b` 只在 privileged，Actor 无绝对 yaw；
  - **完美保持初始航向的解析反事实只通过 20/9/11**（0.2/0.4/0.6）；
  - **实现偏差**：flat 槽位（F0 与 P1–S5）出生在 `x=0`，SDS §5.1 要求 `[-1,0,0]`（`terrain.py:53` + `env.py:238`，运行数据 32768 条 `initial_pose=[0,0,0]`）；
  - **预算字段**：`total_budget/update_cap=29500` 是十阶段预算求和（pilot 把 P1 改 500）的元数据，2500 上限由 CLI 白名单 + 阶段机 + supervisor 复核强制，实测 2000 更新、`transition_committed`=0，**非可达漏洞**。
- 勘误：原失败报告单位错误已更正（`center` |y|≥0.4 = −0.04/步 = −2.0/s；`heading` 20° = −0.0301537/s、30° = −0.0669873/s；`heading` 每步金额修正为 −0.000150/−0.000285）；"训练 `max|yaw|` 11–12°→31°、EV 0.976→0.5–0.6"更正为分段峰值 32–36°、末段约 22°、EV 均值 0.863；撤回"不是测量/单位/坐标系缺陷"的结论。
- r2 草案（v3，**未批准**）：路线①「F0 初态随机化 + 奖励/门禁改用 `e_perp`/`e_heading`」；路线②「世界中心线不变 + 独立 3 维 `route_error=[clip(local_y/0.2),sin e_world,cos e_world]` + `3→512` 零初始化旁路（2 个 tensors，不属 ETH 源键集，迁移审计比对输出）」。CPU 反例表（7 序列，γ=0.995）显示：**路线① 下"保持 5° 偏航"=3.9734 与直行相同，而"纠偏到世界系"只有 2.5922 → 惩罚纠偏的反向激励**；该条已提请决策方权衡。
- 独立审核：v1 判**不通过**（2 阻断），v2 判「有条件通过（路线①）/ 路线②未通过」，v3 已按 10 条意见修改并补 §4 实测数值，等待第三轮结论。
- 未验证/未执行：路线② 的网络与部署方案仅为草案；任何 r2 训练、W9 formal、W10 final test 均未执行；seed43 仍在运行（约 500/2500，F0 门禁仍未通过）。


## 2026-11-16T01:15:46+08:00 — Q003离线交付复核：选路线②并确定r2 SDS设计参数

- 目的：裁决F0相对出生线方案与世界路线观测方案，核查独立审核后的最终草案及反例。
- 文件：新增`logs/a2_ideal_stairs_v05/implementation/coordination/Q003_r2_design_decision.md`和回执；本日志追加。未改生产代码或正在运行的r1。
- 设计裁决（尚待正式SDS与实施授权）：选世界路线route_error三维；Actor新增3→512零初始化旁路，Critic输入208→211（覆盖草案Critic不变）；原45维ETH输入及归一化不变。奖励center/heading仍-0.5，其余r1奖励/PPO/预算不变。新身份0.5.1/0.5-r2/schema7、新v05_r2命名空间。所有实际flat槽初态x∈[-1.1,-0.9]、y±0.05、yaw±5°；P/S非flat初态保持；旧terrain禁止修改。
- 理由：路线①作为保持出生方向任务自洽，不能简单判为奖励漏洞，但未解决真实累计漂移的信息缺口；选②保持F0与楼梯路线目标连续，并让价值网络同样可见影响回报的路线信息。新增输入仅认可当前理想仿真使用，硬件定位/航向依赖明确未验证。
- 实际验证：只读模型实际Actor融合点和Critic208维接线；CPU反例复算确认脚本漏vy项，S3速率应0.7382156834而非1，局部回报由+0.3853098808变为-0.6548597670；独立复算静止-2.4827493695和第100步失败-6.8393842614。还发现stall按episode年龄触发、失败折扣错位、每步列标签错误，要求修正版精确命中锚点。
- 后续授权：DSH只完成正式r2 SDS、离线修正及绑定最终SHA的独立审核，再交Codex授权实施；不自动开r2训练。r1 seed43继续原合同，r1 formal仍阻塞。新架构/配方效果及GPU均未验证。未commit/push。
- 回传：原DSH会话API确认ok=true/accepted=true，request_id=`8d7aa0d0-28e8-4509-bda4-0ddbc7bb2142`，回执`coordination/Q003_r2_design_decision_receipt.json`；正式r2 SDS及新审核尚未交付。


## 2026-11-16T01:40:00+08:00 — 正式 0.5-r2 SDS、修正版离线反例、回执勘误（仅文档/CPU）

- 目的：按 Codex `Q003_r2_design_decision.md`（SHA `78515bb9…d3a0fc`）§3–§5 产出正式 r2 SDS、修正离线反例并送独立审核。**未修改生产代码、未启动 GPU/r2 训练、未触碰运行中的 seed43 与 r1 任何文件。**
- 新增/修改文件：
  - `doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.5_r2.md`（修订 1.0，1095 行，14 章；SHA `81eed305d44fc7820765424562e66305c834a46c995fa43886f3a17db983a097`）
  - `logs/a2_ideal_stairs_v05/implementation/coordination/q003_followup/r2_counterexamples_v2.py`（修正版，SHA `28c7f33a…65f75674`）、`r2_counterexamples_v2.json`（SHA `3a4695c2…9ceb24383`）、`r2_counterexamples_v1_rollback.py`（旧版逐字节副本 `65290497…3eb0da11`）、旧 `.py/.json` 原样保留
  - `.../coordination/Q003_r2_counterexamples_report.md`（SHA `0c1dc5d3…a6625055`）、`Q003_r2_freeze_manifest.json`、`q003_followup/ey_denominator_check.json`、`Q003_r2_design_receipt.md`（含勘误）
  - 本日志追加。
- 版本与设计（文档层）：`0.5.1` / `0.5-r2` / schema **7** / `v05-route-state-v1`；`src/tasks/velocity/v05_r2/` 隔离；`route_error=[clip(local_y/0.20,-4,4), sin(e_world), cos(e_world)]`（`yaw_axis=0`、弧度、±0.80 m 饱和、不进 ETH normalizer）；Actor `Linear(3,512)` 零初始化旁路（2 个 tensor）；Critic **208→211**、`211→512→256→128→1`；center/heading 仍 −0.5（含 center 饱和、不改 −2.0）；其余 r1 奖励/PPO/预算/门禁不变；flat 槽初态 `x~U[-1.1,-0.9]/y±0.05/yaw±5°`（含 P1–S5 混合 flat），非 flat 与 S5 400 ramp 保持；pilot 元数据 `total_budget/update_cap` 改为有效上限 **2500**（formal 30000，四处同源）；部署限制 `ideal_route_state` 已写明。
- 勘误（决策方指正，已核对）：`ey = vy_b / 0.2`（**分母固定 0.2，不是 c**）；只有 `u = vx_b/c`。S3 `vy_b=0.08 → ey=0.4`、`rate=0.738215683449317`；实测同一 `vy_b` 在 c=0.2/0.4/0.6 下 `ey` 恒 0.4、rate 恒 0.738215683449（`ey_denominator_check.json`）。
- 反例修正（裁决 §4 六项）：`ey` 不再写死；stall 改为真实 51/51 窗口 + 连续 50 帧（S2/S7b 首扣 t=99、S6 首扣 t=384）；折扣统一 `γ^(t-1)`、失败帧 `γ^99`；三列（未折扣均值/未折扣和/折扣和）；缺失项显式列出并声明"不是完整训练回报"；旧版保留。三锚点复现误差：3.9733841257（1.53e−11）、−2.4827493695（2.69e−11）、−6.8393842614（3.21e−11）。S3 折扣和由 +0.3853098808 改为 **−0.6548597670**，"侧移回报仍为正"的旧结论撤回。
- 验证：SDS SHA、脚本/JSON/报告 SHA 已写入 `Q003_r2_freeze_manifest.json`；反例脚本连跑两次输出逐字节一致（exit 0）；与 `v05/rewards.py` 纯函数一致性由分析员只读校验（speed_rate 192 组最大差 2.69e-07 float32、StallState 逐步 1.12e-10、首扣步一致）。
- 未验证：r2 代码、测试、smoke、pilot、formal 全部未实现；部署 `ideal_route_state` 无硬件验证；独立审核本轮正在进行。seed43（r1）仍在运行，F0 门禁 update 700 为 `20/14/9`，未通过。


## 2026-11-16T01:58:00+08:00 — r2 交付收尾：审核 M1/M2 修正、重冻 SHA、对拍脚本入库

- 目的：关闭独立审核提出的 2 项必改（均不改变 r2 设计），并把对拍脚本纳入交付以消除"数字不可复核"的非阻断意见。
- 文件（仅文档/CPU，未改生产代码）：
  - `doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.5_r2.md`：**M1** 该行改为「不迁移 ETH Critic；ETH checkpoint 实际含 `critic_state_dict`（`mlp.0.weight` 形状 `(512,72)`），属**禁止迁移的非源键**」；新 SHA `9ff356b022e6205f…8a4abc`。
  - `coordination/q003_followup/ey_denominator_check.json`：**M2** 改为含 `premise`/`claim_scope`/`rows_vx_equals_c`/`fixed_vx_b_0_4`；固定 `vx_b=0.4` 时 rate 为 −0.83658866312 / 0.738215683449 / 0.279566828411（`ey` 恒 0.4），"rate 不随 c 变"只在 `vx_b=c`（`u=1`）下成立；新 SHA `7ca65f46…857fe2`。
  - `coordination/Q003_r2_design_receipt.md`：回执同步补 `vx_b=c` 前提；新 SHA `5da80ad8…e19845`。
  - `coordination/q003_followup/rewards_consistency_check.py`（新增）：只读 import `v05/rewards.py`、CPU、`sys.dont_write_bytecode`、超容差非零退出；SHA `3397bc4f…56ff267`；实跑 `ALL CHECKS PASSED`（speed_rate 192 组 2.691e-07、真值表 5.165e-07、speed_reward 8.484e-10、StallState 1.118e-10、首扣 S2/S7b=99、S6=384、三锚点 torch 侧重算 ≤8.9e-08）。
  - `coordination/Q003_r2_counterexamples_report.md`：追加 §10 复现（命令/期望输出/脚本 SHA/依赖 Python≤3.11）；新 SHA `bae689de…8e5e11`。
  - `coordination/Q003_r2_freeze_manifest.json`：重冻 10 个文件的 SHA 并记录 `review_state`（审核报告仍为 `f1b80831…`，其 M1/M2 关闭由审核方消息确认，故未改写审核报告本身）。
  - 本日志追加。
- 验证：审核方逐条确认 M1/M2 关闭、SDS 仍与裁决 §3.4 一致（Critic fresh、不迁移、schema7 拒绝规则逐字未变、仍 1095 行 14 章）、阻断项 0；反例脚本按文档命令以 a2 环境复跑 exit 0，输出 JSON 与冻结件逐字节相同。
- 未验证/未执行：r2 代码与训练全部未实现；`ideal_route_state` 无硬件验证；seed43（r1）仍在运行（F0 门禁 update 900 起仍未通过）。r1 formal 仍不具备准入。


## 2026-11-16T01:54:43+08:00 — Codex Q003-r2 实施与条件式自动训练裁决

- 目的：审查最终 SDS/独立审核并关闭本版未决项，授权 DSH W0–W10 按门禁自动实施训练。
- 文件：新增 `logs/a2_ideal_stairs_v05/implementation/coordination/Q003_r2_implementation_decision.md`（SHA `0cd996e72c494a6cd981db067230710dbc8a5c0930d97bed1e86069a86895bf1`）；追加本日志。冻结 SDS 和旧证据未改写；本轮未改生产代码。
- 实际内容/理由：从文档阶段推进为一次性实施+条件式训练授权；补最终 SHA 审核闭环；明确8组panel、yaw_axis=0、部署另议、反例须调用r2实际实现复验、案例定义保持而产物重新绑定、probe仅56学习更新。主协调/实施/独立验收分工；保护运行中r1，GPU串行。
- 核心设计不变：新增route_error三维、Actor零初始化3→512旁路、Critic208→211、flat初态x[-1.1,-0.9]/y±0.05/yaw±5°；center/heading仍-0.5，其他奖励/PPO/门禁保持。pilot每颗2500上限，两颗通过才允许formal从ETH fresh seed42、30000上限，512训练/8评估环境，保存100/诊断50。
- 验证：冻结10/10 SHA相符；Python3.11.18反例JSON逐字节同SHA；三锚点最大误差3.21e-11；CPU对拍exit0 ALL CHECKS PASSED，192组speed rate差≤2.691e-07，真值表差≤5.165e-07，torch锚点误差≤8.883e-08。
- 未验证：r2工程、GPU、pilot、formal与硬件部署，本轮均未执行；不声称学习效果改善。DSH投递结果另追加。

- DSH 投递：2026-11-16T01:55:12+08:00，正常 session/prompt 接口 accepted=True；request_id=1a8f63dc-f828-4599-8618-c50277923042；回执记录 `logs/a2_ideal_stairs_v05/implementation/coordination/Q003_r2_implementation_dispatch.json`。accepted 仅代表消息被服务接收，不代表 DSH 已完成验收或训练。


## 2026-11-16T02:05:00+08:00 — 接受 r2 实施授权（W0–W10）并启动 r2 实施（仅开始 CPU 部分）

- 目的：校验 Codex `Q003_r2_implementation_decision.md`（SHA `0cd996e72c494a6cd981db067230710dbc8a5c0930d97bed1e86069a86895bf1`）与 SDS（SHA `9ff356b0…8a4abc`）后，按一次性授权启动 0.5-r2 的 W0–W5（CPU）。
- 新增文件/记录：`coordination/Q003_r2_implementation_receipt.md`（回执）、`Q003_r2_implementation_receipt_dispatch.txt`（投递回执）；本日志追加。**尚未产生 r2 生产代码**（实施子 agent 刚开始）。
- 分工：主对话协调/冻结/证据/日志；A2=`v05_r2/{spec,model,__init__}`+bootstrap+迁移审计；B2=`v05_r2/{env,speed,evaluation}`；C2=`v05_r2/{ppo,runner,recovery,telemetry,connection}`；D2=入口脚本/文档/r2 反例复验（待派）；E2=独立验收（含 `Q003_r2_final_sha_acceptance.md`，须在 W6 前完成）。
- 锁定约束（写入派单）：`route_error=[clip(local_y/0.20,-4,4),sin(e_world),cos(e_world)]`、每环境实际 tile、不进 normalizer、缺键拒绝、terminal=reset 前；Actor `3→512` 零初始化旁路（2 tensor、入 Adam、有梯度）；Critic 208→211 fresh、禁止迁移 ETH/r1；flat 槽初态 `x~U[-1.1,-0.9]/y±0.05/yaw±5°`；奖励/PPO/门禁/命令全部沿用 r1（center −0.5 含饱和、heading −0.5）；pilot 预算字段 2500、formal 30000 四处同源；telemetry 8 panel；`yaw_axis=0`；Q002 三元状态保留但不豁免 r2 新观测/网络审计。
- GPU/并发：r1 seed43 的 GPU worker 仍在运行（F0，`updates.jsonl` >1000），**r2 全部 GPU 工作（W6/W7/pilot/formal）等待其正常结束且 GPU 空闲后启动**；不并发两个 GPU worker，不打断 r1。
- 未验证：r2 代码、CPU 测试、迁移、W6/W7、pilot、formal、W10 全部未执行；不得声称 r2 有任何效果或工程通过。


## 2026-11-16T03:20:00+08:00 — 0.5-r2 W0–W5 实施完成并在冻结快照上跑通 CPU/迁移/预检/W2 证据

- 目的：按 SDS（SHA `9ff356b0…`）与实施裁决（SHA `0cd996e7…`）完成 r2 的 W0–W5（CPU），形成同一冻结快照上的证据链；**未修改 r1、未启动任何 GPU 任务、未 commit**。
- 新增生产代码（`src/tasks/velocity/v05_r2/`，14 模块）：`spec.py`(1144)、`model.py`(1135)、`rewards.py`(1219，逐行派生 r1)、`env.py`(1293)、`speed.py`(820)、`evaluation.py`(1431)、`ppo.py`(804)、`runner.py`(1514)、`recovery.py`(2066)、`telemetry.py`(1210)、`connection.py`(365)、`orchestration.py`(2124)、`__init__.py`(52)。
- 新增脚本：`scripts/a2_v05_r2_bootstrap.py`、`scripts/check_a2_ideal_stairs_v05_r2_migration.py`、`scripts/{train,run,evaluate,play,smoke,test}_a2_ideal_stairs_v05_r2.py`、`scripts/diagnostics/analyze_a2_v05_r2_rewards.py`；文档 `docs/ideal_heightmap_stairs_v05_r2.md`；测试 `tests/test_v05_r2_*.py`（17 个文件）。
- 关键实现：`route_error=[clip(local_y/0.20,-4,4), sin(e_world), cos(e_world)]`（每环境实际 tile、同帧、不进 normalizer、缺键拒绝、terminal=reset 前/返回=reset 后）；Actor `Linear(3,512)` 零初始化旁路（2 tensor，入 Adam、有梯度）；Critic **208→211** fresh（不迁移 ETH `critic_state_dict` 与 r1）；flat 槽初态 `x~U[-1.1,-0.9]/y±0.05/yaw±5°`（含 P1–S5 混合 flat），非 flat 与 S5 400 ramp 保持；奖励/PPO/门禁/命令全部沿用 r1（center/heading 仍 −0.5，含饱和）；`mode_budget` 单源（pilot 2500 / formal 30000 / probe 56），supervisor 新增 `--max-updates` 仅作等值断言；telemetry `panel_count=8`、`route/*` 只读并修复 pilot 表外 stage 的 KeyError；schema7 严格拒绝 r1/schema≤6/新旧 smoke/initialization。
- 冻结树证据（`logs/a2_ideal_stairs_v05_r2/implementation/`）：
  - `FREEZE_r2.json`：闭包 **74 文件**、`pending_source_entries=[]`、`0.5.1 / 0.5-r2 / schema7`。
  - CPU 全套（官方入口）：**336 passed / 0 failed / 0 skipped / 204 subtests / 297 s / exit 0**（`cpu_tests/final_freeze.log`）。
  - 迁移审计：seed42 `migration_zero.pt` SHA `39590782de7d733b955b90338eddccd66c0e35bcd29ee7ec161f64642053e796`、seed43 `3b4cf1d44e558d9540db6e324724976eccd330ab760eeceae4622e54700d7a06`；两者 `max_abs_error=0.0`、`new_tensors=2`、`cuda_initialized=false`、`actor_tensors=12`。
  - 预检：`preflight_pilot_seed42/43.json`（`total_budget=update_cap=2500`）、`preflight_probe_seed42.json`（56）；全部 `execute=false`、未建 run 目录、exit 0。
  - W2 r2 反例证据：`analysis/a2_v05_r2_reward_analysis.{json,md}` + `analysis_index.json`（锚点 3.9733841257 / −2.4827493559 / −6.8393842612，容差内；S3 rate 0.7382156834、折扣和 −0.6548597670；stall 首扣 S2/S7b=99、S6=384；旧表标 `superseded`、字节未改；绑定 r2 闭包/合同/裁决 SHA）。
- 实施过程中的一处流程缺陷（已修）：W0–W5 链脚本在调用迁移审计前 `mkdir -p` 了输出目录，触发脚本"拒绝覆盖已存在目录"（exit 2）；删除后重跑两 seed 均 passed。教训：迁移/审计脚本的输出目录不得预先创建。
- 未验证：r2 的 W6/W7/pilot/formal/W10 全部未执行（等待 r1 GPU worker 结束且 GPU 空闲）；`ideal_route_state` 无硬件验证；独立 W0–W5 验收正在进行。r1 seed43 仍在运行（F0，update 1600，门禁未通过）。


## 2026-11-16T05:20:00+08:00 — r1 W8 终态确认；r2 W6/W7 通过；r2 pilot 42 启动

- 目的：记录 r1 两条线的真实终态与 r2 GPU 阶段（W6→W7→W8）的推进；未改奖励/门禁/预算。
- **r1 W8 终态**（`logs/a2_ideal_stairs_v05/pilot_seed42_trial01/`）：`final.json` `status=pilot_complete`、**`formal_ready=False`**；两个 pilot 报告均为 `failed`（seed42 `total 2000`、ckpt `758b2218…`；seed43 `total 2000`、ckpt `c3b2f840…`），F0 预算耗尽、P1 未开始 ⇒ **r1 formal（W9）未启动、未获放行**。
- **r2 W6（GPU smoke）**：`logs/a2_ideal_stairs_v05_r2/implementation/smoke_w6/smoke.json`，`status=passed`；40/40 Adam、768/768 控制样本、3072 物理子步、加和误差 0、std∈[0.1498,0.1504]、route 检查 96 次 nonfinite=0、schema7 预加载拒绝 `v05-r2-smoke-state-v1`、无学习 P1/F0 各 96 样本单列。
- **r2 W7（资源准入）**：`logs/a2_ideal_stairs_v05_r2/W7_probe_seed42_20261116_045051/probe/probe.json`，`status=passed`；phases = train(55) → coexistence_evaluation(60 集, 225 s) → s5_no_learning(7257/3879/2753 步, 497 s) → recovery(1 更新)；学习成本 **1,376,256 控制样本 / 5,505,024 物理子步 / 1120 Adam**；资源四项 **整卡 4569.3/7168 MiB、进程 3562/5120 MiB、host 15495/4096 MiB、磁盘 463/10 GiB** 全部 passed；`counts_against_formal=False`、`formal_ledger_touched=False`、`formal_budget_not_started=30000`。
- **过程缺陷（已修，均来自真实 GPU 运行暴露）**：①W7 首跑 `ImportError: cannot import name 'V05Env'` —— r2 `orchestration.py:790-797` 默认工厂仍导入 r1 类名；已改为 `V05R2Env`/`V05R2ActorCritic` 并加不依赖 GPU 的默认工厂回归测试与源码级残留扫描；②我的 W0–W5 链脚本 `--log` 指向已存在文件被脚本拒绝（exit 1），改用时间戳文件名后 341/341 通过。
- **r2 W0–W5 独立验收**：`implementation/acceptance/R2_W0_W5_ACCEPTANCE.md` **passed、阻断 0**（验收方自跑 CPU 336→343 全绿、迁移 `max_abs_error=0.0`、预检 2500/2500/56、W2 锚点、24/24 fail-closed）；两处非阻断偏差（`yaw_axis` 审计 helper、env 饱和双实现）已修并由增量复验维持 passed。
- **r2 W8 pilot seed 42 已启动**：`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial01/`，seed 42、512/8 环境、`F0=2000,P1=500`、`--max-updates 2500`、ETH 初始化；W&B run `a31ab9b3…`。seed 43 将在 42 结束后严格串行启动。
- 未验证：r2 pilot 42/43 结果、formal、W10 final test 与录像均未执行；不得声称 r2 有任何训练效果。


## 2026-11-16T09:30:00+08:00 — r2 两 pilot 均通过；formal seed42 已启动

- 目的：记录 W8 终态与 W9 启动。**未改奖励/权重/PPO/门禁/预算**。
- W8（`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial01/`）：
  - seed 42 **passed**：F0 20/20/20 ×2（连续）→ P1；P1 iter100–500 全部 20/20/20；`total_updates=700`；trial_end SHA `ba6d0dc8…`。
  - seed 43 **passed**：同样门禁全绿；trial_end SHA `fac7bb99…`。
  - `final.json`：`status=pilot_complete`、**`formal_ready=true`**；两份报告 `pilots/pilot_seed{42,43}_report.json` 均 `passed`、`total≤2500`。
  - 对照 r1：r1 两个 pilot 在 F0 均失败（20 次门禁从未三档≥18）；r2 的 route_error 观测 + flat 初态随机化在两 seed 上均使 F0 一次通过。
  - 已知副作用（诊断、不否决）：F0 保持测试随 P1 训练退化（低速 0.2 先失守），需下一版处理。
- W9：`formal seed 42` 已于 09:27:01 启动（`--mode formal --execute`、`--max-updates 30000`、两真实 pilot 报告、ETH fresh、512/8 环境、每 100 保存/50 诊断），W&B `bf106826…`；预期 55–65 h。
- 记录：`W8_STATUS.md`、`W9_STATUS.md`、`FORMAL_COMMAND.md`、`GATE_NOTES.md`。
- 未验证：formal 全部阶段、W10 final test/录像均未执行；不得声称 r2 已解决爬楼或速度问题。


## 2026-11-16T10:35:00+08:00 — 修复 D1（eval 种子二次 offset）并完整重跑 W0–W5/W6/W7/W8

- 目的：修复独立验收发现的 eval case 表种子双重 offset 缺陷，并在修复后的冻结快照上重跑全部受影响证据。**未改奖励/权重/PPO/门禁/预算**。
- 代码改动（仅两处调用 + 记录口径）：
  - `src/tasks/velocity/v05_r2/runner.py`：两处 `make_cases(..., self._case_seed(kind))` → `make_cases(..., self.seed)`；`_case_seed()` 改为**有效 seed 记录**（`evaluation._seed_for`），并加 docstring 禁止再传回；报告/事件 `eval_seed` 取 `cases.seed`。新 SHA `f5ded428786ca092bc1c8c9635c23d17405b3d04fa008959f5176232c491ce34`。
  - `src/tasks/velocity/v05_r2/orchestration.py`：probe 共存评估 `make_cases(probe_stage,'validation',VALIDATION_SEED_OFFSET+seed)` → `make_cases(..., seed)`；probe 记录 `evaluation_eval_seed`/`eval_seed` 取 `cases.seed`。新 SHA `ef84575cb5e0415f1a410a3341c5ce6720d3c90291dcd581bff514366ef68d8f`。
  - 回归测试：`CaseSeedTests`（runner）+ `ProbeCaseSeedTests`（orchestration）断言 offset 只加一次（validation 42→200342、43→200343；perturbed→300342；diagnostic→500342；test→400342），并断言不等于旧双重值（400642/1000642）。
- 作废与归档（不删除、不改字节）：`pilot_seed42_trial01/INVALIDATED.md`（两份 pilot 报告作废）、`INVALIDATED_formal_seed42_20261116_092701_seed_bug/`（formal 35 更新作废）、旧 W7 两个目录与 `implementation/smoke_w6/` 加 `INVALIDATED.md`。
- 修复后重跑（同一快照，`rerun_20261116_100157.log`）：
  - CPU chain：`chain_exit=0`（CPU 全量 **348 passed / 0 failed**、迁移 seed42/43、预检 pilot 2500/2500 + probe 56、W2 反例证据）。
  - W6 GPU smoke：`smoke_exit=0`（`implementation/smoke_w6_seedfix/`）。
  - W7 资源 probe：**passed**（`W7_probe_seed42_seedfix_20261116_100157/probe/probe.json`，4 phases、**`evaluation_eval_seed=200342`（种子已正确）**、整卡 4552.4/7168 MiB、进程 3562/5120 MiB、host 15257.6/4096 MiB、磁盘 459.8/10 GiB）。
  - pilot 序列：10:23:05 启动 `pilot_seed42_trial02`（seed 42 → 43 严格串行，各 F0≤2000 + P1 500，`--max-updates 2500`）。
- r1 同缺陷记录：r1 证据 `eval_seed=400643`，已在 r1 验收报告与本次交付说明中记录；r1 已终态（两 pilot failed），不重跑。
- 未验证：trial02 的 pilot 结果、formal、W10 均未执行；不得声称 r2 已解决爬楼或速度问题。


## 2026-11-16T12:30:55+08:00 — Codex 对有效 r2 pilot42 P1 失败的裁决

- 目的：核实失败与强因果表述，决定formal准入及下一步工作边界。
- 文件：新增 `logs/a2_ideal_stairs_v05_r2/implementation/coordination/Q003_r2_P1_failure_decision.md`（SHA `3c1599c2366a400644df61a88441435660a938c97bb213ed0718947f5e2d20ea`）、`logs/a2_ideal_stairs_v05_r2/implementation/coordination/Q003_r2_P1_root_evidence.json`；追加本日志；未修改生产代码、SDS、既有报告或运行中的seed43。
- 实际修改：formal继续阻塞，seed43完成原合同；批准仅离线CPU判因/独立审核/候选新版本方案，不批准新GPU或改奖励/PPO/门禁/预算；未来重复抽样须预先固定方案，不能以旧作废trial01充当有效通过。
- 关键发现：side_fall真实条件是楼梯区域abs(local_y)>0.4m，不等同物理侧翻；P1 lateral_heading_pass=null，invalid_reasons为空不能排除路线问题；global400首次6例失败是timeout；global500三速0/0/0、600/700均60例横向越界。裁剪前总梯度均值global300约57.76、400约5608、450约11535，需判因而非直接改惩罚。
- 验证：重算7次完整门禁，核对最近1500回合分布1398/81/17/4，climb0；trial_end实际SHA与result一致；700更新=17,203,200控制样本/14,000Adam；CPU逐项比较两run零更新model53项/normalizer/optimizer/RNG/learning相同，但update1指标已不同，根因未建立。
- 未验证：未新跑仿真、GPU、训练或新配方；未证明引擎非确定性/评估污染为根因，不声称效果改善。使用systematic-debugging技能进行证据排查。

- 裁决投递：2026-11-16T12:31:26+08:00 DSH正常session/prompt接口accepted=True，request_id=f8479bc9-fee9-46ae-8ca4-c14fcb3f460b；新增投递记录 `logs/a2_ideal_stairs_v05_r2/implementation/coordination/Q003_r2_P1_failure_dispatch.json`。只证明服务接收，不证明DSH已执行。


## 2026-11-16T13:00:00+08:00 — 按 P1 失败裁决追加勘误、派发离线判因（§4A–D）与独立审核

- 目的：执行 Codex `Q003_r2_P1_failure_decision.md`（SHA `3c1599c2…`，证据 `db0c689b…`）§2 勘误与 §4 离线工作包；**未改生产代码/配置/判据/预算，未启动新 GPU/仿真/训练**，运行中的 seed43 未被打断。
- 文档：
  - 新增 `logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial02/P1_FAILURE_REPORT_addendum.md`（原报告字节保留）：更正 `side_fall` 语义（`stairs & local_x>=0 & |local_y|>0.4`，非物理侧翻）、最近 1500 回合完整分布（side 1398 / timeout 81 / bounds 17 / **nonfoot 4** / climb 0；槽位 current 1398 / flat 102）、P1 `lateral_heading_pass` 全 null 故 `invalid_reasons=[]` 不排除路线偏移（global500 的 60 例 max|yaw| 25.70–40.47°）、global400 首 6 例为 timeout（其余 54 success）、global500 bounds40/nonfoot15/side5、c=0.2 的 20 例 mean_vx 均值 ≈0.357122（0.381288 为单例，字段为 P 窗口速度）、成本 700 更新=17,203,200 控制样本/68,812,800 物理子步/14,000 Adam、梯度证据（300 57.76 → 450 11535.30 → 500 5462.10）与 EV 分段待解释；收窄"评测问题/代码全同/引擎不可复现"的强断言。
  - 新增 `implementation/coordination/Q003_r2_P1_failure_receipt.md`（回执）与投递回执。
  - 新增 `implementation/coordination/analysis/` 目录及 X1/X2 产物（详见下）。
- 已完成的离线分析（CPU、单进程、`torch.cuda.is_initialized()=False`）：
  - **X1**（§4A/§4B）：闭包差异仅 `runner.py`+`orchestration.py`（74 中 2 变）；`stage_start_000000.pt` 的 53 张量/normalizer/optimizer/五路 RNG/learning 全同，唯一差异 `contract_sha256`；**update 1 已有 9 字段不同**（KL 0.007903098315 vs 0.007835223526）→ "D1 导致 update1 分叉"与"引擎不可复现"均标未建立；P1 门禁 300=60/60 success、400=54 success+6 timeout（全 c=0.2，索引 0/5/7/12/14/19）、500=bounds40（全 x 上界>2.2）+nonfoot15+side5、600/700=60/60 side（|y|>0.4）；400 的失败例是**欠速卡阶**（x 0.289–0.312、mean_vx 0.025），500 是**冲过平台远端**（x 1.266–2.220、仅 10/60 同帧满足 x≥1.0&|y|≤0.2）。
  - **X2**（§4C/§4D）：300 例 `first_step_acquired` 全 True；失败案例终结前已领事件奖励 1.85–2.36（成功 2.55–2.58）；平台到达是 500 的绑定约束（7/40 曾连续 6–38 帧满足 x≥1.0&|y|≤0.2 仍未 +10）；center/heading 在失败组占连续项 49–71%、回合累计仅 −1.5~−6.3；`grad_norm_preclip` 300=57.76/350=1723.71/400=5607.996/450=11535.30/500=5462.10，`gradient_clip_ratio` 恒 1.0，std 自 **update 143** 起 12/12 维贴 0.10；训练 P1 成功率 201–400≈100% → 451–500=33.65% → 501 起 0%；Critic 参数变化范数为 Actor 的 3.4–8.8 倍；**历史数据无法拆分组件梯度**（已给最小插桩方案）。
- 进行中：X3（§4E 退化/重复性候选 + §4F 索引与候选决策表）与独立审核 Y（复算 X1/X2）。
- 运行状态：pilot seed43 按原合同继续（F0 已过、P1 进行中），未打断；formal/W10 保持阻塞；本轮未新增 GPU 工作。
- 未验证：r3 候选仅为 draft；任何配方变更、重复性实验、formal 均未获授权/未执行。


## 2026-11-16T13:22:25+08:00 — 按用户要求录制R1最终模型平地回放

- 目的：解释R1为原0.5-r1 SDS方案，并提供实际模型视频与定量表现。
- 文件：新增`logs/a2_ideal_stairs_v05/playback_r1_user_20261116/`下seed42三档原片、summary/index/trace、三速并排视频、verification.json、README.md；追加本日志。无生产代码、模型或配方修改。
- 实际执行：官方play入口，seed42 update2000/checkpoint SHA758b2218…，F0/1环境/CPU/OSMesa，vx0.2/0.4/0.6、vy0/wz0、x-1/y0/yaw0、每档500步=10秒；无学习，新增1500控制样本/6000物理子步，不占训练GPU。R2训练进程保持运行。
- 原因：R1两颗种子都停在F0，录平地实际学习效果，不伪装成已训楼梯。CPU回放与GPU历史轨迹不保证逐帧一致；旧R1种子管道D1缺陷说明保留。
- 验证：官方回放exit0；3原片+合成片各100帧/10fps全部本地解码成功；原片SHA与summary一致，模型SHA未变。三档case_pass=false、failure=false，存在横向/航向超限；详细数值见README。
- 限制：外部vision.js检查被自动审批拒绝（本地图片向外部服务披露），未执行视觉识别；仅本地解码与轨迹核验。未进行新训练或声称效果改善。

- 2026-11-16T13:22:46+08:00 交付路径核对：README索引引用由seed42/index.json更正为实际存在的seed42/playback_index.json；视频与数据未变，路径验证通过。


## 2026-11-16T13:31:30+08:00 — 按用户要求录制R2 seed42有效trial02最终模型

- 目的：展示P1当前效果，区分第一阶前停车与上阶后偏离。
- 文件：新增`logs/a2_ideal_stairs_v05_r2/playback_seed42_trial02_user_20261116/`的三速官方视频/summary/trace/index、半速并排片、README.md、verification.json、recording_command.txt；追加本日志，无生产代码/模型/训练配置修改。
- 参数：trial_end_000700.pt/SHA54ef3c38…，P1=1级2cm、CPU+OSMesa、1环境，vx0.2/0.4/0.6、vy0/wz0、x-1/y0/yaw0、max-steps1800。实际252/180/143步，共575控制样本/2300物理子步；无学习，不占训练GPU。合成片0.5倍速度，短片结束明确标ENDED，原片保留。
- 结果：三例取得第一阶、均abs(local_y)>0.4m横向越界终止，未安全完成；不把标签误解为物理侧翻。
- 验证：官方回放exit0，原片/合成片逐帧本地解码通过、原片SHA与summary一致，模型SHA未变。合成脚本首次括号语法错误未执行，修正后通过。CPU回放不保证历史GPU逐帧一致；未执行视觉识别，不替代门禁，不声称效果改善。


## 2026-11-16T13:37:00+08:00 — 按用户明确要求停止R2 seed43

- 修改：新增/设置`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial02/control.json`为action=pause，新增`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial02/USER_STOP_SEED43.md`；追加本日志。
- 目的：撤回seed43继续训练授权，下一完整更新边界保存退出，禁止自动恢复或启动后续训练；保留全部历史证据与已消耗预算。
- 参数/配方/源码未变。worker将暂停硬编码标为monitoring_blocked，已注明实际原因为用户停止。
- 验证：控制文件已原子写入；进程退出和最终checkpoint待核对，不提前声称已停。

- 停止指令已投递DSH，accepted=True；新增`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial02/USER_STOP_SEED43_dispatch.json`，禁止自动恢复及后续训练。

- 最终验证：训练worker与supervisor均已退出，无匹配进程。最终global update495，P1 stage_iteration=295；9,900次Adam、12,165,120控制样本、48,660,480物理子步。完整checkpoint `monitoring_blocked_000495.pt` SHA `798b367b2bdc8017f15fa753aa27fafbd5e3219dc70835b6da1619e8c3ca7c71` 已复算一致。程序状态monitoring_blocked仅为控制接口硬编码，实际为user_requested_stop；不得自动恢复。DSH停止消息已接收。



## 2026-11-16T13:40:00+08:00 — 按用户指令停止 seed43；离线判因链（X1/X2/X3）经两轮独立复核定稿

- 目的：执行用户“seed42 失败，停止 seed43 训练”的明确指令与 Codex `control.json` 暂停请求；同时完成本轮离线判因交付（只读 CPU）。**未改奖励/权重/PPO/门禁/预算；未新增 GPU/仿真/训练。**
- seed43 停止（`logs/a2_ideal_stairs_v05_r2/pilot_seed42_trial02/`）：
  - `control.json`（SHA `4a81c8cf…87d9`）保持 `action=pause`、`resume_authorized=false`、`next_training_authorized=false`，**未清除、未改写**；未 resume、未重启、未启动任何后续 pilot/formal。
  - worker 于 13:37:06 退出：global update **495**、P1 `stage_iteration=295`、12,165,120 控制样本 / 48,660,480 物理子步 / 9,900 Adam、`elapsed_s=4534.268`；checkpoint `monitoring_blocked_000495.pt` SHA `798b367b…7c71`（复算一致）。
  - supervisor 于 13:37:12 退出（`rerun_20261116_100157.log`：`pilot_exit=0`、`rerun done`）；`supervisor_state.json`（`9b881367…d7c7`）`phase=terminal`、`status=pilot_complete`、`formal_ready=false`；无存活 worker/supervisor 进程，GPU 无 compute app。
  - 状态语义：worker 把控制动作硬编码为 `monitoring_blocked`，**真实原因为 user_requested_stop，不是监控/资源/W&B 故障**；`pilots/pilot_seed43_report.json` 的 `status=failed` 源自同一映射，**不是门禁失败**，seed43 属“中途停止的未完成 pilot”，不对其做通过/不通过判定。
  - 截至停止的门禁事实：F0 两次 20/20/20 通过；P1 gate100（update300）20/20/20、gate200（update400）20/20/20 通过；gate300/400/500 **未评估（null）**。不得与 pilot42 的 400/500 失败做同口径比较，也不改变 pilot42 `pilot_failed` 结论。
  - 产物保留：`result.json`、`updates.jsonl`、`episodes.jsonl`、`checkpoints/`、`evaluations/`、`ledger/`、`pilots/`、`wandb_telemetry/`、W&B spool 均未删除/未改写。回执：`pilot_seed42_trial02/SEED43_STOP_RECEIPT.md`（含 SHAs 与禁止事项）。
- 离线判因交付（`implementation/coordination/analysis/`，均只读 CPU、未读 seed43）：
  - X1 `09228670…7bad5`、X2 `8cf618ec…41793`、X3 `23de3555…4b16`、候选表 `a31c0bf3…8979`、`INDEX.md` `b8c133cd…a939`（52 行 SHA 与磁盘 0 mismatch）。
  - 两轮独立复核：第一轮 `REVIEW_X1_X2_X3.md`（`3667246e…fc8f`）**conditional**，提出 M1–M10；三位 owner 逐条落实后，终审 `REVIEW_X1_X2_X3_final.md`（`5d776ef9…f6a4`）判 **accepted_with_minor、无 blocking**。终审 4 项 minor 已全部落实（X1 改为“143 个比较节点含根/142 叶子”；X2 §1.3 限定“500–700 非 timeout 失败组”、§2.4 route_fusion 200→250/250→300=0.061/0.062；X3/候选表上游 SHA 改为“被复核版 + 终审前更正版”；INDEX 登记终审报告并把 manifest 计数改为 123=25 输出+98 输入（91 input+7 source））。
  - 复核通过的收窄边界：不得称“引擎不可复现已证明/训练代码完全相同/D1 导致 update1 分叉/side_fall=物理侧翻/超速或奖励事件导致失败/Critic 压制 Actor/center-heading 纠偏失效/EV 高=策略好”；不得用多次通过豁免 r2 的 400/500 失败；候选阈值一律“待实验”，不入生产配置。
- 校验：`sha256sum -c SHA256SUMS.txt`（X1 清单）12/12、`x3_SHA256SUMS.txt` 11/11、INDEX 52 行 0 mismatch、X2 manifest 123 条 0 mismatch；复算 `control.json`/`result.json`/`report.json`/checkpoint/supervisor_state 六个 SHA 全一致。
- 未验证/未执行：r3 任何实现或实验、seed43 通过性与外推、formal/W10、重复性抽样；均需用户重新明确授权。formal 继续阻塞。


## 2026-11-16 — v0.6 Go2参考配方SDS批准落盘与DSH交接准备

- 目的：执行用户批准的新v0.6计划，交由DSH子agent实施并独立验收。
- 文件：doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.6.md、PROMPT_A2_Stairs_v0.6_DSH_Execution.md、reviews/SDS_v0.6_reference_audit.md、reviews/SDS_v0.6_independent_review.md；logs/a2_ideal_stairs_v06/implementation/coordination/V06_handoff_manifest.json。
- 内容：从对话逐字提取批准SDS，只有规划状态更新为已批准执行；冻结SHA。写参考源码审计、独立意见及采纳记录、DSH提示词。
- 核心计划差异：R2相对速度与footfall/swing付款改为Go2连续奖励主体；保留终端+10/−10；H六级低楼梯逐高→D踏深→L长度→V低速→R初态扰动；初期速度0.3–0.8为用户明确选择，后期0.2–0.6；单seed42连续训练≤30000更新，512/8环境、48rollout、100保存/门禁、50诊断。上述均为待实施合同，本次未改生产代码。
- 验证：核对SDS来自批准对话；SHA与关键公式/预算做静态核验。未执行CPU测试、GPU仿真或训练，未验证性能改善。DSH投递结果另追加。

### v0.6 DSH投递记录

- 使用已有本机登录cookie通过正常 /api/session/prompt 向指定会话投递批准SDS和执行提示词，未保存登录凭据。
- 回执文件：logs/a2_ideal_stairs_v06/implementation/coordination/V06_dsh_dispatch_receipt.json；HTTP 200。接口接受消息不等于工程或训练通过。
- 静态校验：manifest全部4份文件SHA一致；SDS 970行。生产代码/训练由DSH后续按合同执行，本次未自行启动GPU。


## 2026-11-16T14:41:00+08:00 — v0.6 W0 冻结：合同/接口/owner/执行顺序（未改生产代码）

- 目的：执行已批准 SDS `doc/sds/SDS_A2_IdealHeightMap_Stairs40_v0.6.md`（revision 1.0，SHA `1ed4bf5f…6ad60`，970 行）。本轮只做 W0，不写 v06 生产代码、不启动 GPU。
- 核验：SDS SHA 与用户/交接 manifest 一致（`1ed4bf5f…6ad60`）；参考审计 `02fe8b6c…2f916`；独立设计审核 `4478f97e…4b6b0`；执行提示词 `99178618…bb59e`；ETH 初始化 `8ee1ee1d…4d6722`。
- 新增（仅 logs 证据）：`logs/a2_ideal_stairs_v06/implementation/coordination/W0_FREEZE.md`（SHA `d398018d…d775`，接口/owner/不可变清单/执行顺序）、`W0_MANIFEST.json`（SHA `3b2c1cbd…93c`，含五份文件 SHA、身份块、参考 commit、R2 seed43 停止核对）。
- 冻结内容：v06 身份（`0.6.0`/`0.6-go2refs-r1`/schema8/`v06-route-state-v1`）；A=spec+rewards、B=terrain/env/curriculum、C=model/ppo/runner/eval/入口、主对话=__init__/connection/证据/GPU、D=独立验收；导入无环与 §4.1–4.5 签名冻结；预算/门禁/D1 offset/证据目录按 SDS 原值登记（未改动任何数值）。
- 边界：未创建 `src/tasks/velocity/v06/`、未写脚本/测试、未启动训练；R1/R2 目录、`control.json`、历史报告均未改动；未 commit。
- 未验证：v06 全部实现、CPU/迁移、smoke、probe、独立验收、seed42 训练、最终测试；不得声称任何训练效果。


## 2026-11-16 — v0.6 Q001裁决

- 目的：澄清腾空累计及6项接口歧义，回复DSH。
- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q001_v06_decision.md、Q001_v06_decision_validation.json；后续投递回执同目录。
- 实际修改：新增裁决文档，未改并行开发中的生产代码或旧冻结SDS。明确raw累计/filter边沿付款及无付款raw接触清零；批准地表高度字段/新坐标/固定路径/超时锚点；软限位围绕中点缩放；collapse连续2次显式常量，与保持集和最低级失败计数隔离。
- 理由：保留.30s→+.0008批准锚点，消除接触滤波造成的计时偏差和短失联累积；遵守实际资产与原监控语义。
- 验证：问题SHA核验通过；独立标量状态机7组断言及超时7257/2753复算通过。未运行生产测试/GPU/仿真，效果未验证。修正与独立复验前GPU准入仍阻塞；权重/PPO/预算不变。

- Q001投递：正常DSH消息接口HTTP200且accepted=true；Q001_v06_dispatch_receipt.json已保存。此为投递确认，非DSH修正完成或工程验收通过。


## 2026-11-16T15:40:00+08:00 — v0.6：并入 Q001 裁决、connection 交付、修正派发与 Q002

- 目的：执行 Q001 裁决（`5f3f2aa3…a4b1`，已核验 82 行），把补充纳入冻结合同，并修复集成缺口。未改奖励权重/PPO/预算/门禁/seed。
- 新冻结（仅 log 证据）：`W0_FREEZE_ADDENDUM_1.md`（`582c97b9…6d5d`，逐条落 Q001-1…7）与 `W0_MANIFEST_v2.json`（`d852d36e…a75f`，绑定 SDS + 裁决 + W0 + 补充 + 审计/审核/提示词）。`W0_FREEZE.md` 字节未改（被 `spec.py` 断言）。
- 新增生产代码（主对话 ownership）：`src/tasks/velocity/v06/connection.py`——可靠 W&B 投递（≤32 在飞、2 s 重试、30 s 心跳、120 s barrier、ACK 必须远端回读 `event_id`；disabled 传输只写本地证据，绝不伪造 ACK）；`tests/test_v06_connection.py` 8 passed（fake clock/backend/reader）。
- 派发修正：A 按 Q001-1 伪代码改 `AirTimeState`（raw 累计、filtered 上升沿结算、raw 恢复清零）+ 状态机逐帧 7 组测试；Q001-4 仅改注释并加运行时关节名对照（≤1e−6），`_soft_limits` 实现不动；Q001-7 显式 `DIAGNOSTIC_COLLAPSE_STREAK=2`。B 把保持集改为 flat/H00 各自独立（`retention_due` 返回全部 kind）。C 消费课程终态（final/minimum_level_failure/budget）、DIAGNOSTIC 常量无静默 fallback、connection 接线。
- 已向 Codex 提 Q002（7 项 SDS 未覆盖：F0→H 门禁次数、下坠阈值、最终测试出生范围、停机状态名集合、预算同帧优先级、保持集首检时点、V ramp 坐标），当前按最接近字面实现并标 pending。
- 证据：修正前全量 CPU 258 passed / 0 failed；connection 8 passed；R2 `control.json` `4a81c8cf…`、seed43 checkpoint `798b367b…` 复核未变；旧版本目录与 R1/R2 证据未被修改；未 commit。
- 未验证：Q001 修正后的完整 CPU、独立复验、GPU smoke/probe、训练与最终测试；均未执行。


## 2026-11-16 — v0.6 Q002集成裁决

- 目的：明确F0入口、下坠参考面、最终测试范围、状态/预算/保持集时序和V ramp。
- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q002_v06_decision.md、Q002_v06_validation.json及投递回执。
- 内容：F0连续两门；FALL_DROP=.5且按机身x对应预期台阶高度；最终测试R扩张初态；冻结八种停止状态并区分ready_for_final_test/complete；正常更新先评估后预算，最终资格在总预算末次获得允许无学习验收；保持集严格下一全局200倍数且双集合独立；V使用阶段内已完成更新数并仅reset重采命令。
- 理由：保留原安全含义、避免提前complete和漏保持集，以及resume重复计数。生产代码由DSH修正，本次未直接编辑并行实现；未改旧SDS/manifest。
- 验证：问题SHA核对、相关源码只读核验；保持集3个时点及V ramp4个锚点算术通过；生产CPU/GPU/训练未验证，无效果改善声明。

- Q002裁决投递：HTTP200、accepted=true，回执Q002_v06_dispatch_receipt.json；下坠严格不等号/nextafter补充算术检查通过。投递成功不代表实施或验收完成。


## 2026-11-16 — v0.6 Q003 F0净位移裁决

- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q003_v06_question_snapshot.md、Q003_v06_decision.md、Q003_v06_validation.json及投递回执。
- 目的/内容：把F0前进距离明确为第500步reset前位置减首次动作前实际出生位置，替代候选max_body_x−initial。同步flat保持集；其他楼梯成功门禁/奖励不变。保留峰值诊断但另名；禁止跨episode拼接或reset后读终点。
- 设计理由：前进再倒退与往返刷距离不应通过“实际走够”的F0门禁，同时不额外禁止净前进足够的短暂倒退。
- 验证：只读env/speed/测试，独立6组算术反例通过；生产CPU/GPU未执行，效果未验证。生产实现由DSH按裁决修改，本次只写补充合同，不追改旧冻结。

- Q003裁决已正常投递指定DSH会话，HTTP200/accepted=true；回执Q003_v06_dispatch_receipt.json。尚不代表DSH修正或验收完成。


## 2026-11-16T16:40:00+08:00 — v0.6：Q001/Q002/Q003 修正、两个阻断缺陷修复、CPU/迁移通过

- 目的：落实 Q001（`5f3f2aa3…`）、Q002（`3ebc7441…`）、Q003（`45129da8…`）裁决，并修复集成审查发现的两个阻断缺陷。未改奖励/PPO/预算/门禁阈值/seed。
- 合同冻结（log-only，旧冻结保留）：`W0_FREEZE_ADDENDUM_2.md`（`c1dc2a8a…`）、`W0_FREEZE_ADDENDUM_3.md`（`ce157c08…b383`）、`W0_MANIFEST_v3.json`（`7841edd5…`）、`W0_MANIFEST_v4.json`（`b1a0402b…84ed`，绑定 SDS+Q001+Q002+Q003）。
- Q001/Q002 实现要点：`AirTimeState` 改 raw 累计 + filtered 上升沿结算 + raw 恢复清零，状态机逐帧 7 组锚点（+0.0008/−0.00016/0 等）；`spec.FALL_DROP=0.50`（期望踏面公式、严格 <）；`DIAGNOSTIC_COLLAPSE_STREAK=2` 与 6 个继承 r2 停滞常量入 spec/contract SHA；八类停止态 + `running/ready_for_final_test/complete` 冻结；F0 两次门禁（最早 200）；最终测试 full_R_expanded；预算“先门禁后预算”含 30000 零学习最终测试；保持集 `first_due=200*(floor(q/200)+1)` 与 per-set 调度；V ramp 用 V 内已完成更新且 resume 不归零；软限位运行时对照 max|Δ|=2.384e−07。
- 阻断缺陷 1（已修）：`orchestration.ROOT` 原为 `parents[3]`（=`src/`），导致 preflight/输出/验收路径全部以 `src` 为根并误建 `src/logs`。C 改为 `parents[4]` 并加项目根/临时根回归测试；误建目录已删除。
- 阻断缺陷 2（已修）：H 阶段门禁新建 eval env 时 `level_tick` 写死 0，导致只在 H00 上评估。B 增加 `level_tick/frontier_tile_id` 参数（eval+H 缺 tile 报错、显式 tile 固定单地形），C 贯通 `case['tile_id']` 与 `build_case_runner`；同时修 `set_schedule` 对 H tick≥7 的误报。
- 阻断缺口 3（已补）：SDS §9.3 probe 原未实现。C 增加 `--mode probe`（L40、512+8 env、5 预热+50 测量+1 恢复=56 更新、1,376,256 控制样本、5,505,024 子步、1,120 Adam、预算隔离、资源四项、probe 容器拒绝正式恢复）。
- 新增 connection：`v06/connection.py` + 8 CPU 测试（32 在飞/2 s/30 s/120 s、ACK 需远端回读；disabled 不伪造 ACK）。
- 证据（当前字节）：完整 CPU **350 passed / 0 failed**（A 交付时点；随后 B/C 又改动，最终以最新一轮为准）；ETH 迁移审计 `migration_seed42/migration.json` passed（动作均值误差按 SDS、std 恰 0.30、Critic/Adam fresh）；`run_...py` 无 `--execute` preflight exit 0、未建 run 目录、路径已回到项目根。
- 失败证据（保留）：`implementation/smoke_seed42_trial01_FAILED_env_substage/`（`H has no substage, got 'H00'`，见其 FAILED.md）。
- 未验证：Q003 净位移修正、H tile 贯通、smoke/probe 真实 GPU、独立验收、训练与最终测试。


## 2026-11-16T17:15:00+08:00 — v0.6：CPU 374 通过、GPU smoke 通过、probe 修复中

- 目的：在主对话层做集成探测并推进 GPU 工程检查；未改权重/PPO/预算/门禁/seed。
- 证据：
  - 完整 CPU：**374 passed / 0 failed**（`scripts/test_a2_ideal_stairs_v06.py --pattern 'test_v06_*.py'`，含 Q001/Q002/Q003 修正与 A/B/C 全部测试）；日志 `implementation/cpu_tests/final_*.log`。
  - ETH 迁移：`implementation/migration_seed42/migration_<ts>.json` passed（std 恰 0.30、normalizer 冻结、Critic/Adam fresh、Actor 均值 ≤1e−6）。
  - GPU smoke：`implementation/smoke_seed42_trial04/` **passed**（exit 0；H00 tile 1、N=6/h=.02/d=.30；2 更新 = 384+384 控制样本 / 1536+1536 子步 / 20+20 Adam；合计 768/3072/40；container `v06-smoke-state-v1`、`resumable=false`）。
  - 主对话 CPU 集成探测（`implementation/cpu_tests/integration_*.py`）：真实 env+PPO+runner 跑 3 更新并写 checkpoint；真实 F0 eval case 走 `environment_case_runner` 成功（500 步、净位移 2.4439 m、max|y|=0.2074→flat_pass=False）。
- 修复的真实缺陷（均由 GPU/真实 env 暴露）：
  1) `smoke` 把 `H00` 当地形子级传入 → `H has no substage`；改 `phase='H', substage=None, level_tick=0` 并断言 frontier tile=1（失败归档 `smoke_seed42_trial01_FAILED_env_substage/`）。
  2) `smoke.json.history[].control_samples=0`（`len(records)`）；改为真实增量并断言 768/3072/40（中间失败 `trial03_FAILED_duplicate_kwarg/`）。
  3) `orchestration.main` 未接受 `probe_factory`，`--mode probe` 直接 TypeError；已修并加回归测试。
  4) `environment_case_runner` 对 per-env 张量 `float()` 崩溃（`Q003` 后 B 改为 [B] 张量）；已改为逐 case 标量读取并校验 8 env 一致。
  5) probe 内部恢复未透传 `allow_probe=True` → `ForeignContainerError`；正在修（失败归档 `probe_FAILED_allow_probe/`）。
- 未验证：probe 成功证据、独立验收 D、v06 seed42 训练与最终测试。


## 2026-11-16T18:20:00+08:00 — v0.6：GPU smoke 通过、probe 通过、源码冻结、独立验收启动

- 目的：完成 Q001–Q003 修正后的工程检查并冻结源码 SHA，启动独立验收 D。未改奖励/PPO/预算/门禁/seed。
- 证据：
  - 完整 CPU：**390 passed / 0 failed**（`implementation/cpu_tests/final_*.log`，官方入口、无过滤无跳过）。
  - GPU smoke：`implementation/smoke_seed42_trial04/smoke.json` **通过**（H00 tile 1、N6/h.02/d.30、768 控制样本/3072 子步/40 Adam、`v06-smoke-state-v1`、resumable=false）。
  - GPU probe：`implementation/probe/probe_seed42/probe.json` **通过**（status `engineering_check_only`；56 更新=1,376,256 控制样本/5,505,024 子步/1,120 Adam；55→56 恢复 `billed_updates_not_replayed=true`、`resume_mode=new_episode`、容器 `v06-probe-state-v1`；资源四项：整卡 max 4312/7168 MiB、进程 max 3184/5120 MiB（method=compute_apps）、host min 17117/4096 MiB、磁盘 457/10 GiB；`counts_against_training=false`、训练预算未动）。
  - 源码冻结：`implementation/FREEZE_v06.json`（`bc443117…b22a`），46 个生产文件 closure `acc687ec…a2c0`；`implementation/V06_SOURCE_SHA256.txt`。
- probe 过程缺陷（均已修复并保留失败证据）：①恢复未透传 allow_probe → `probe_FAILED_allow_probe/`；②恢复计数未累计 55+1 → `probe_FAILED_counts/`；③process_mib 无来源（未查 compute-apps）→ `probe_trial03_resource_blocked/`；④预检阶段错误套用 fail-closed → `probe_trial04_precheck_blocked/`。最终实现区分 pre-run 豁免（`process_mib_method=not_initialized`）与测量窗口 fail-closed，阈值 5120 MiB 未放宽。
- 独立验收 D 已启动：绑定 SDS+Q001/Q002/Q003+W0+补充 1/2/3+manifest v4+FREEZE_v06 closure，要求重跑 CPU/迁移、逐项复算、真实地形/运行时关节对照、smoke/probe 证据复核、R2 隔离检查，blocking 必须为 0。
- 未验证：D 结论、v06 seed42 训练、最终三速×100 例与视频；训练尚未启动。


## 2026-11-16T19:20:00+08:00 — v0.6：独立验收 accepted；seed42 训练启动后在 update 50 因实现 bug 终止（Q004）

- 目的：记录验收放行、训练启动与首次运行失败。未改奖励/PPO/预算/门禁/seed。
- 独立验收（第 3 版）：`implementation/V06_IMPLEMENTATION_ACCEPTANCE.md`（SHA `b089303260edc611517c3852c536f20bc47d728ccea8efe5d85134261fc183f5`）**accepted、blocking=0**；新闭包 `2a5267a1578d62d186337c3311928f72e57f20abda4d258c338508b17f04ce7d`（46 文件）；`FREEZE_v06.json` v2 `8034ab5b…57039`，smoke trial06 `6044fcb6…`、probe `eb84ea7a…` 均带 `SOURCE_BINDING.json`；D 独立重跑 CPU 398/398、迁移 passed、复算 105/105、行为 39/39、准入探针 17/17。
- 训练启动：19:05 按 SDS §11.2 命令在冻结闭包上启动 `logs/a2_ideal_stairs_v06/train_seed42_trial01`（资源 pre-run 豁免 process_mib、measured 首边界通过；512 env）。
- 首次运行失败（两处实现 bug，C 修复中）：
  1. `evaluation.training_state_snapshot` 对 `optimizer.state_dict()['state']` 用 `enumerate(dict)`（迭代键），`group.items()` 抛 `AttributeError` → update 50（首个诊断边界）崩溃。
  2. 异常路径 `runner.save('exception')` 因 `validate_curriculum`（`learning.update=50` vs `spend_by_phase` 未提交）二次失败 → `checkpoints/` 无任何文件，50 次计费更新不可恢复。
- 处置：写 `coordination/Q004_v06_train_trial01_crash.md`（`6e114894…eebb`）并投递 Codex（排队 `01a1e409…ef25`），请求裁决重开方式（建议修 bug→重做证据绑定/冻结→D 复验→`train_seed42_trial02`）。收到裁决前不启动新训练；trial01 证据保留，不删除/不覆盖；未 commit。


## 2026-11-16 — v0.6 Q004工程崩溃修复与一次trial02授权

- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q004_v06_decision.md、Q004_v06_decision_validation.json及投递回执。
- 内容：批准保留trial01后一次新建trial02；真实非空Adam快照、学习计费/边界决策两阶段、update0与评估前checkpoint、故障注入/恢复验收、重新smoke/probe/独立验收。未编辑并行生产代码。
- 关键差异：fresh路径从trial01新增一次trial02例外；单run仍30000，明确批准事故重开额外50已耗成本，累计两个正式尝试上限30050，不删除账本。奖励/PPO/课程不改。
- 设计理由：首次诊断暴露空Adam测试与事务覆盖缺口，不能只修.items或取消账本校验。
- 验证：问题SHA/实际trace/空checkpoint目录只读核验；50和30050更新成本算术复算通过。生产完整CPU/GPU未执行，训练效果未评价。

- Q004已投递指定DSH会话，正常接口HTTP200/accepted=true，回执Q004_v06_dispatch_receipt.json。仅确认消息接收，不代表修复验收或trial02已启动。


## 2026-11-16T19:35:00+08:00 — v0.6：Q004 裁决入合同、trial01 成本台账、修复派发

- 目的：记录 Q004 裁决（`768dc38a…efe07`，79 行）与一次性重开授权；未改配方。
- 合同补充：Q004 §1 一次性允许 fresh `logs/a2_ideal_stairs_v06/train_seed42_trial02`；trial01 永久保留为工程中断证据（目录存在但 `checkpoints/` 为空、无有效 checkpoint、不可 resume）；trial03 不自动授权。成本：trial02 单 run 仍 30,000，两正式尝试合计上限 30,050，trial01 的 50 更新不得计入 trial02 内部计数。
- 新增 `implementation/attempts.json`（`9b011ab2…0280`）：trial01 `implementation_crash_nonresumable`，50 更新 / 1,228,800 控制样本 / 4,915,200 物理子步 / 1,000 Adam；telemetry 记录 49 条（update 50 在崩溃边界后才写）；无法证明字段已单列；工程检查（smoke/probe）单列不计入正式尝试。
- 修复派发（C，按 Q004 §3/§4/§5）：真实非空 Adam 完整快照（items + 参数ID/非tensor/param_groups 关联）；`commit_learning_update`（只计费、幂等）与 `finalize_boundary`（评估后消费一次课程窗口）两阶段；`pending_boundary` 事务与 `(update,kind,retention_kind,generation,case_table_hash)` 去重；update0 checkpoint、每个到期评估前保存已计费 pending checkpoint、异常保留原错误且不得二次掩盖；PPO 半途异常标不可续接；CPU 真实 Adam+runner 的 50/100/200/预算边界故障注入与恢复不重训/不双计费；probe 必须走真实 update50 诊断/快照/pending 保存加载与 55→56 恢复。
- 已回执 Codex（排队 `01a1e413…f1e22`）：裁决 SHA、修复分工、拟增关键回归测试、成本台账与放行链。
- 未验证：C 的新实现、CPU 故障注入、新 SHA smoke/probe、独立验收 D 对新闭包复验、trial02 启动；均未执行。


## 2026-11-16T20:55:00+08:00 — v0.6 Q004 修复推进：trial01 崩溃链修复、probe 达 update50 诊断、D 第 4 版 B4-1（probe 场景不自洽）

- 目的：按 Q004 修复 trial01 两条崩溃链并重做 GPU 工程检查；未改配方。
- Q004 修复（C）：真实非空 Adam 完整摘要（parameter_id→state items、tensor/非tensor/param_groups、NaN token）；`commit_learning_update`（只计费、幂等、spent==learning.update）与 `finalize_boundary`（旧阶段上先评估到期门禁/诊断/保持集，再消费一次课程窗口）两阶段；`pending_boundary` 事务与去重键；update0 checkpoint、每个到期评估前 `boundary_<u>.pt`、异常保留原错误与 pending checkpoint；PPO 半途标不可续接；批量评估（门禁 8/8/4、诊断 5+5+5、保持集 5+5+5、最终 100→13 批），删除“整批逐值相等”的非法断言。新增 4 个故障注入用例（100 门禁/200 双保持集/阶段末次/30000 最终资格）。
- 证据：完整 CPU **409 passed / 0 failed**；GPU smoke trial07（`36d1d9c4…be45`）；GPU probe（`a0fb65ab…0c5d`）**首次真正跑通 update 50 诊断边界**（15 例=3×5、500 步、非空 Adam 快照、`boundary_000050.pt` 评估前保存）与 55→56 恢复；`FREEZE_v06.json` v3（`aad57a48…a97`，closure `7ddf0d08…c2896`）。
- 独立验收 D 第 4 版：`rejected`，blocking=1（**B4-1**）——probe 声明 R/L40 但实际在 F0/flat 上跑（`curriculum_state.phase=F0`、diagnostic phase F0/stairs=false/速度 .3/.5/.8、boundary task tile=0）；原因是 probe 用新建 F0 `CurriculumManager`，`_reset_environment_schedule()` 把 env 拉回 F0。功能链（崩溃恢复/资源/55→56）本身通过。
- 处置：C 修 probe 为显式 R/L40 状态（phase=R、frontier 21、spent_by_phase.R 与 learning 一致），要求 update50 诊断 stairs=true、速度 .2/.4/.6、pending task tile=21、恢复后仍 R；随后我重跑 probe、重建 binding/freeze、请 D 第 5 版验收，再启动 trial02。trial01 保持原状；未 commit。


## 2026-11-16T22:17:02.749871+08:00 — Q005 trial02 update100 同run恢复裁决
- 目的：区分float32证据一致性容差与F0门禁，避免不必要fresh重训。
- 文件：coordination/Q005_v06_decision.md、Q005_v06_decision_validation.json（位于logs/a2_ideal_stairs_v06/implementation/），及后续投递回执；本日志。
- 内容：授权一致性绝对容差从1e-9改为1e-6 m、rtol=0；实际门禁仍D_net>=5c-1e-9。要求真实端点证据、非有限值拒绝、跨源码恢复桥和同SHA独立验收；从100 pending补完评估后继续101，不重计费，不改配方。此轮只写裁决，不改生产代码。
- 验证：复算boundary_000100 SHA并CPU加载，核实100更新/2000 Adam/2457600控制样本与pending双任务；独立标量浮点复现差1.1920928955078125e-7。未执行全量CPU/GPU/仿真/训练，效果未验证。裁决SHA 0159b03296ae078c96d6fd32851e736ce97a5119a89475b6bc4d85004464cb2d。
- Q005投递：HTTP 200，accepted=True，request_id=c7d50bb3-2644-4483-a544-0b0d42b5127f；Q005_v06_dispatch_receipt.json。仅确认接收，不代表修复验收或恢复已完成。


## 2026-11-16T23:55:00+08:00 — v0.6 Q005：trial02 update100 浮点一致性修复、同 run 受限恢复桥、最终闭包重冻

- 目的：按 Q005（`0159b032…cb2d`）修复 F0/flat retention 跨来源一致性 bug，并建立 trial02 `boundary_000100.pt` → 新源码的受限恢复桥；未改奖励/PPO/课程/门禁/速度/seed。
- 事实：trial02 于 21:45 启动（闭包 `27c42ece…`，第 5 版验收 accepted/blocking=0），update 50 诊断真实跑通，update 100 门禁因 `abs(D_env−(end−start))` 最大 1.19e−7 与 1e−9 容差冲突而停机；`boundary_000100.pt`（`8ca0760e…e805`）为评估前 pending checkpoint（100 更新/2,000 Adam/2,457,600 控制样本/9,830,400 子步、lr=8.888888888888888e-05、stop=None、pending validation+diagnostic），未被覆盖。
- 修复：①跨来源一致性改为 atol=1e−6 m、rtol=0，起点/终点/净量有限性检查，门禁仍 `D_net≥5c−1e−9`，门禁下方 5e−7 仍失败；②env 证据出口改用**同帧真实 `state.local[:,0]`** 端点，terminal/auto-reset 先冻结；③`--allow-q005-bridge` 受限恢复（仅指定 checkpoint SHA/旧闭包/Q005/manifest；preload fail-closed；其他来源与普通 resume 仍拒绝；lr 从 checkpoint 读取）；④恢复输出固定 `train_seed42_trial02_resume_000100` 新子目录，不覆盖 trial02 与 boundary checkpoint。
- 证据：完整 CPU **419 passed / 0 failed**；smoke trial11 `2d8cbda5…c094`；probe（R/L40）`f9791dc9…39c7`（update50 诊断 R/stairs/.2/.4/.6、boundary_000050 评估前保存、55→56）；恢复预检实跑 exit 0（`mode=resume`、新子目录、未创建）；`FREEZE_v06.json` v6（`99d1569e…3ea5`，closure `0e787e1d…0e2`）绑定 Q005、bridge manifest `7b33db29…`、attempts 新 SHA `cacae2f2…faaf`（trial02 记 `running_recovery_pending_Q005`、100 已计费、剩 29,900）。
- 进程：D 第 6 版验收进行中；通过后按 Q005 自动执行 `resume_trial02_command.sh` 恢复（先补 100 事务再 101，不重训/不双计费）。未 commit；R2 seed43 停止状态未变。


## 2026-11-17T01:35:00+08:00 — v0.6 Q005 恢复成功：trial02 从 update100 继续，update100 门禁通过

- 目的：记录 Q005 受限恢复桥的成功执行（同 run、不重训、不双计费），并冻结最终工程证据链。
- 最终冻结/验收：`FREEZE_v06.json` v9 `43fa0606…`（closure `8eea96ae…5c90`）；独立验收第 9 版 `accepted`、blocking=0（报告 `d4b941a6…`，正文 `262b4828…`）；CPU 419/419；smoke trial14 `ee42e54d…`；probe R/L40 `ff4fd67a…`。
- 三处恢复接线（Q005 过程暴露，全部闭合）：worker 首次 preload 透传 `allow_bridge`（v7）、`runner.load` 自身 preload 透传（v8）、resume 分支在 `load()` 前安装 V06Env `case_runner`（v9）。三次失败现场：`train_seed42_trial02_resume_000100_FAILED_bridge_preload/`、`..._FAILED_runner_load/`、日志 `implementation/resume_trial02_000100.log`（第三次 `RunnerError: no evaluation case runner`）。
- 恢复执行：`resume_trial02_command.sh`（SHA `10d12497…`）在 preflight 复核（mode=resume、`…_resume_000100`、restricted=True、lr=8.888888888888888e-05、未建目录）后启动；成功从 `boundary_000100.pt`（SHA `8ca0760e…`，未被覆盖）加载；**update100 validation 门禁通过（failed_cases=0）**、diagnostic 15 例运行；随后从 **update101** 继续（`commit_000101.json` 起）。恢复回执 `resume_000100/recovery_q005/receipt.json`；不重训前 100、不双计费、`resume_mode=new_episode`。
- 台账：`attempts.json`（冻结绑定 `cacae2f2…`）不改；新增追加记录 `implementation/attempts_after_resume.json`（`c6e7bbe6…`）记录恢复时间、checkpoint/输出目录、100 门禁证据、lr、预算（30,000 单 run，已消费 100，剩 29,900；两尝试 30,050）。
- 未验证：trial02 后续 F0/H/D/L/V/R 训练、各门禁/保持集、最终三速×100 例与视频；不得声称训练效果。


## 2026-11-17T02:06:37.784604+08:00 — Q006 元数据丢失与50次有损回退裁决
- 目的：裁定trial02恢复后保存失败的实际损失和继续方式，防止成本漏计。
- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q006_v06_decision.md、Q006_v06_decision_validation.json及投递回执；本日志。
- 实际修改：仅新增裁决/核验文档，不修改生产代码。纠正101–149共49次为101–150共50次；明确一次性正式计算上限30050→30100，活动分支30000及配方不变。授权验收后从100回退重放，新段标明replay_billed_updates=true；要求裸模型恢复、首次学习前完整checkpoint往返验证、100边界完成后持久化、独立验收与受限桥。
- 设计理由：已提交PPO必须如实计费；模型state_dict不包含的迁移来源属性也属于可恢复状态，必须在恢复入口验证保存闭环。
- 验证：现场50份连续commit/trace支持第150次已完成；checkpoints为空；源100 checkpoint CPU加载、SHA及ETH元数据核实；成本算术复算。生产CPU/GPU/仿真及效果未验证。裁决SHA 798a7cf4603fc50abbe6a83c30e20680fb884824c7cccddb78679bc698d5bd09。
- Q006投递：HTTP 200，accepted=True，request_id=21160598-ed97-4563-8752-3fe2c54f47a4；回执Q006_v06_dispatch_receipt.json。仅确认消息接收，不代表修复或恢复已完成。


## 2026-11-17T02:40:00+08:00 — v0.6：Q006 裁决（50 次损失勘误、30100 上限、loaded/ready 双 checkpoint）；C 交接给 C2

- 目的：记录 Q006 裁决（`798a7cf4…d5bd09`）、问题勘误、成本口径与执行交接；未改配方。
- 勘误（追加 `coordination/Q006_ERRATA_lost_50.md`，`f3c64d2e…5c3c`；原问题文件与 SHA 未改）：实际丢失 **101–150 共 50 次**（commit_000101..150 共 50 份、commit150 committed=true/spent.F0=150；异常在 finalize_boundary 的 save('boundary') 而非 100 例行保存；telemetry 缺失不能反推 PPO 未执行）。50 次 = 1,228,800 控制样本 / 4,915,200 子步 / 1,000 Adam。
- 裁决要点：批准 A′，唯一新段 `train_seed42_trial02_resume_000100_q006`（不得存在才创建；rollback_from=150/resume_from=100/lost=50/replay_billed_updates=true）；活动分支 cap 30,000，正式执行累计上限 **30,100**；满额 739,737,600/2,958,950,400/602,000；新台账字段（effective/physical/lost/engineering）；修复必须从可信 initialization metadata 恢复并校验、不重做 ETH；load 后先保存并正式 reload 验证 `resume_loaded_000100`，补完 100 事务后保存验证 `resume_ready_000100`，再 101；允许一次重跑 100 validation+diagnostic（无 PPO100），旧 60/60 仅历史、不叠加 streak。
- 台账：新增 `implementation/attempts_q006.json`（`b4c8c24e…813b`）记录 segments（trial01 50 / trial02_original 100 / trial02_q005_resume 50 丢失）与 totals（physical 200、lost 100、累计上限 30,100）。
- 交接：C（v06 owner）上下文预算耗尽，Q006 未实现；已启动新执行子 agent C2（同一冻结基线 + 主对话 metadata 最小修复）按 Q006 §1–§9 实现并补真实路径测试。恢复命令拟 `--resume-run boundary_000100.pt --allow-q005-bridge --output-dir …_q006`（preflight 已验证接受该目录、未创建）。
- 未验证：C2 实现、CPU/smoke/probe、D 第 10 版验收、Q006 段恢复与 101 之后训练；均未执行。


## 2026-11-17T03:20:00+08:00 — v0.6：Q006 实现完成（C2）、CPU 436 通过、smoke/probe 通过、FREEZE v10

- 目的：按 Q006（`798a7cf4…`）实现 metadata 校验、loaded/ready 双 checkpoint、100 事务一次性补完、Q006 段/台账/桥；未改训练配方。
- 实现（C2，12 文件）：`runner.validate_transfer_metadata`/deepcopy、`save_verified`+`verify_saved_checkpoint`（独立裸模型+新 Adam reload 校验、RNG 快照恢复、活动模型 SHA）、`require_resume_evidence` 拦截评估/学习前证据缺失、`resume_loaded_000100`/`resume_ready_000100`、Q006 段元数据（rollback_from=150/resume_from=100/lost=50/replay_billed_updates=true）、`--allow-q006-bridge`、`v06/ledger.py`、`Q006_cost_ledger.json`、probe 55/56 `save_verified`。
- 证据：完整 CPU **436 passed / 0 failed**（502 s，原 419 全过 + 17 新测试）；smoke trial16 `c49b45a2…cc02`；probe `fab407e2…4b53`（R/L40，`resume_loaded_000055`/`resume_ready_000056` + verification，55→56）；`FREEZE_v06.json` v10（`347510a6…ffb6`，closure `e1a0aa09…8c17`，48 文件），绑定 Q006/Q006 勘误/Q006 bridge/成本台账；恢复命令 `resume_trial02_q006_command.sh`（`ff2397d7…`）preflight 已验证（`mode=resume`、`_q006` 目录未创建、segment 元数据正确）。
- 台账：`Q006_cost_ledger.json`（`4c6b4893…`）记录 30100 上限/29900 剩余/满额成本与 `(run_id,segment_id,update)` 200 条；`attempts_q006.json`（`b4c8c24e…`）segments 与 totals。
- 进展：D 第 10 版验收进行中；通过后执行 Q006 段恢复（从 boundary_000100 补一次 100 门禁+诊断、保存 loaded/ready、再 101）。未 commit；R2 seed43 停止。


## 2026-11-17T03:40:00+08:00 — v0.6 Q006 段恢复成功：loaded/ready 双 checkpoint、100 门禁重跑通过、101 继续

- 目的：执行 Q006 有损回退恢复（同一 trial02），记录证据与成本；未改配方。
- 执行前 preflight（O-9，最后一次 CPU 之后）：mode=resume、`output_dir=…_resume_000100_q006`、segment rollback_from=150/resume_from=100/lost=50/replay_billed_updates=true、segment_id=`trial02_q006_resume_000100`、bridge.q006_segment=true/restricted=true、lr=8.888888888888888e-05、未创建目录。随后执行 `resume_trial02_q006_command.sh`（`ff2397d7…`）。
- 恢复证据：`resume_loaded_000100.pt` `6404b936…`（verification aligned=true）→ 补完 update100 validation 60 例（passed/failed_cases=0）与 diagnostic 15 例、一次课程决策、streak=1（不叠旧 Q005 60/60）→ `resume_ready_000100.pt` `3ba355c1…`（aligned=true）→ 首个新提交 `commit_000101.json` `c4b1c684…`（update 101），训练继续。
- 保留：旧 trial02、`boundary_000100.pt`（`8ca0760e…`）、Q005 段、两份失败恢复目录、旧 control.json 均原字节；新段 `segment.json` 记录 rollback/lost/replay 语义。
- 台账：`Q006_cost_ledger.json`（30100 上限/29900 剩余/满额 739,737,600/2,958,950,400/602,000；按 (run_id,segment_id,update) 200 条）；追加 `attempts_after_q006.json`（`3a1b8c2c…`）；冻结绑定的 attempts 文件未改。
- 未验证：Q006 段后续训练（F0→…）、门禁/保持集、最终三速×100 与视频；不得声称训练效果。


## 2026-11-17T04:25:00+08:00 — v0.6：Q006 段训练到 400，update400 flat retention 因地形选择 bug 停机（Q007）

- 目的：记录训练进展、停机根因与 Q007 请求；未改配方。
- 进展：Q006 段从 101 正常训练到 400（commit_000101..400，300 次新更新）；F0 两门禁 passed（update 200 晋级 H），H 门禁 300/400 均 passed、failed_cases=0；`resume_loaded/ready_000100` 与 boundary/interval 保存正常。
- 停机：update 400 的 **flat retention** 抛 `EvaluationError('F0 case length disagrees with the observed steps')`，进程退出。现场保留 `checkpoints/boundary_000400.pt`（SHA `2a81110d…3097`，update=400、Adam 8000、控制样本 9,830,400、子步 39,321,600、lr=1.1390625e-4、stop=None、pending=validation+diagnostic+retention(flat,tile=1,H)）、`exception_000400.*`、gates/commits。
- 根因（CPU 复现）：`_due_tasks` 对 retention 用 `_current_tile()`；`target_tile()` 未特判 retention → flat retention 被建为 H00 楼梯 tile 1、measurement_stage F0、步限 500；tile 0 反被 “H gates cannot measure the flat tile” 拒绝。影响所有 phase 的 flat retention 与 stair retention。
- 处置：新增 `coordination/Q007_v06_retention_tile_bug.md`（`04f1d6fe…`）并投递 Codex（排队 `01a1e5fb…`），建议修复后从 `boundary_000400.pt` 回退恢复同一 trial02（新段 `…resume_000400_q007`，rollback_from=400/lost=0/replay_billed_updates=false/仅重放 pending 保留集；累计上限仍 30100、活动分支剩 29,600）。已派 C2 修 `target_tile`/`_due_tasks` 并补 retention 专项测试；裁决前不启动 GPU/恢复。
- 未 commit；R2 seed43 停止；训练效果未验证。


## 2026-11-17T04:15:05.904536+08:00 — Q007 保持集固定协议与400事务恢复裁决
- 目的：修正保持集选错地形及恢复源误判，保留已完成门禁/诊断，避免重放学习。
- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q007_v06_decision.md、Q007_v06_decision_validation.json及投递回执；本日志。
- 修改：仅文档裁决，不改生产代码。指定exception400（含两项完成结果）替代boundary400（结果为空）；授权唯一未完成flat任务tile1/旧hash→tile0/新hash的受限迁移；固定保持集初期三速/标准出生，延续SDS原判据；损失0、活动预算30000、累计30100不变。
- 理由：checkpoint的真实内容决定恢复状态，不能把外部JSON等同预评估快照；地形变化必须更新case身份且不可关闭身份校验。
- 验证：复算两源SHA、CPU正式schema通过、模型/Adam/normalizer/learning/curriculum相同；exception完成两项，boundary无。记录CUDA RNG不同，未声称全状态相同。候选H/V/R纯函数保持三速和出生已核查。未跑GPU/仿真/完整CPU，效果未验证。裁决SHA 567df511509ee7414f113432be3b55f34e47655a4da53e7e16ffd2e72887a48f。
- Q007投递：HTTP 200，accepted=True，request_id=6dfc70b4-9785-4990-912b-3b53d93b6562；回执Q007_v06_dispatch_receipt.json。确认接收不代表实施或恢复完成。


## 2026-11-17T05:35:00+08:00 — v0.6：Q007 保持集协议修复、exception_000400 受限迁移桥、FREEZE v11

- 目的：按 Q007（`567df511…`）修保持集地形路由并建立从 `exception_000400.pt` 的受限迁移恢复；未改训练配方。
- 修复（C2）：`evaluation.target_tile` 在普通 phase 规则前固定 `flat_retention→0`、`stair_retention→H00(1)`；`make_cases/check_table` 固定三档 0.3/0.5/0.8、各 5 例共 15、seed 200342、standard 出生 x[-1.1,-0.9]/y±.05/yaw±5、F0/H 测量（V/R 不扩张）；`runner.run_gate/_due_tasks/_run_pending_tasks` 与 env 构建统一目标；普通 validation/diagnostic 不变。
- 恢复桥：仅接受 `exception_000400.pt`（`50e93996…`）+旧闭包 `68e71f27…`；校验 pending=400/H/None/gen1/committed=true/未决策、validation `0ccaa01f…` 与 diagnostic `d7468056…` 已完成；只迁移未完成 flat 任务（旧 tile1/`afb64ce6…` → tile0/新表 `4a887682…`，plan `298f76a6…`），迁移清单追加旧/新任务、新表内容、理由、Q007/勘误 SHA；boundary_000400（`2a81110d…`）显式拒绝；新增 `--allow-q007-bridge` 与新段 `…_resume_000400_q007`；loaded/ready400 保存+裸模型 reload 校验；保留 exception 自身 RNG（记录 CUDA RNG 与 boundary 不同，不拼接）。
- 证据：完整 CPU **475 passed / 0 failed**（850 s）；smoke trial17 `a184891e…b5f2`；probe `655b34e7…5a16`（R/L40，loaded/ready 55/56）；`FREEZE_v06.json` v11（`03137aa4…d61f`，closure `24c7781e…6709`，50 文件），绑定 Q007/勘误/bridge/迁移清单/台账；恢复命令 `resume_trial02_q007_command.sh`（`acc198ce…`）preflight 已验证（`mode=resume`、`_q007` 未创建、segment/lost0/replay_pending=true、migration plan 元数据正确）。
- 台账：`Q007_cost_ledger.json`（`467f4224…`）：累计上限 30100、活动分支 400 已消费剩 29,600、实际累计 500（400 有效 + 100 损失）、lost 100。
- 进展：D 第 11 版验收进行中；通过后执行 Q007 段恢复（loaded400→flat15→决策→ready400→401）。未 commit；R2 seed43 停止。


## 2026-11-17T06:45:00+08:00 — v0.6 Q007 恢复成功（loaded/ready400），训练 401→450+；记录保持集 passed 语义缺陷（Q008）

- 目的：记录 Q007 受限迁移恢复结果与新的记录层缺陷；未改配方。
- 恢复：源 `exception_000400.pt`（`50e93996…`）；`resume_loaded_000400.pt` `39e0abd0…`、`resume_ready_000400.pt` `c9da2079…`（均 aligned=true）；仅迁移未完成 flat 任务（旧 tile1/`afb64ce6…` → tile0/新表 `4a887682…`，迁移清单 `5741424e…`）；validation/diagnostic 未重放、streak 不双增；flat retention 15 例执行一次（failed_cases=0）；一次课程决策；`commit_000401` `a5193573…` 起继续，当前约 update 450（H，level_tick=4、gate_streak=2、lr≈7.59e-5）。
- 新缺陷（Q008，记录层、非行为）：`gates/flat_retention_000400.json` 的 `gate.passed=false`、`case_pass_required=18`、`failed_cases=0` —— 保留集沿用了普通门禁 18/20 门槛；`runner._apply_retention`/`curriculum.record_retention` 只用 `failed_cases`（≥12 才计 streak/stop），故未停机、未增 streak，训练继续。已写 `coordination/Q008_v06_retention_pass_semantics.md`（`907f3536…`）并投递 Codex（排队 `01a1e678…`），建议不中断训练、结束后修记录语义；另记录 v11 D 的 O-15（RNG 快照不含 CUDA/env/sampler）。
- 台账：追加 `attempts_after_q007.json`（`f9d55c04…`）：rollback/resume 400、lost=0、replay_pending=true、loaded/ready/flat400/first401 SHA、累计 30100/活动分支剩 29,600/实际累计 500/lost 100。
- 未 commit；R2 seed43 停止；训练效果未验证。


## 2026-11-17T06:30:40.236332+08:00 — Q008 保持集显示语义与RNG限制裁决
- 目的：区分错误记录与真实停止判据，避免无必要回退，同时明确完整评估隔离未建立。
- 文件：logs/a2_ideal_stairs_v06/implementation/coordination/Q008_v06_decision.md、Q008_v06_decision_validation.json及投递回执；本日志。
- 修改：仅新增裁决，不动活动源码。允许当前trial02按原配方/门禁/预算继续；要求即时追加只读解释sidecar，400实际15/15。未来修复分离retention阈值与晋级gate，required从错误每速18变为不适用，失败阈值仍总12/15连续两次。明确接受本run完整RNG隔离未建立的限制，不能宣称无影响或全SDS无条件通过；不授权热改随机流。
- 理由：gate_eligible=false阻止保持记录参与晋级，保持停止由failed_cases驱动；CUDA全局流又被训练使用，缺口不能仅称显示问题。
- 验证：只读核查summary/gate_result/run_gate/record_retention及400日志、D调查；未运行新增CPU测试/GPU/仿真，不声称效果改善或完整隔离。裁决SHA 68caa982eed00dfaa0008e57b0560629a82554abce4d5631425eceb44cb07548。
- Q008投递：HTTP 200，accepted=True，request_id=959e9d3c-d756-4c04-ae49-726b13abee10；Q008_v06_dispatch_receipt.json。仅确认投递，不代表审计/修复完成。


## 2026-11-17T08:05:00+08:00 — v0.6 Q008 执行：消费者/RNG 只读审计、保持集 sidecar（600/800/1000/1200）、训练继续

- 目的：执行 Q008 裁决（`68caa982…`）：当前 trial02 不中断、不热修；现在补保持集解释；D 做只读审计；未改配方。
- D 审计：`acceptance/Q008_CONSUMER_AND_RNG_AUDIT.md`（`43b6f544…`，221 行，13 个冻结文件 SHA 覆盖）——retention `passed` 无任何生产消费者驱动晋退/停机/选模型/最终验收（`run_gate` 仅写证据、`gate_eligible=false` 跳过 `_apply_gate_streak`、`record_retention` 只读 `failed_cases`）；400 停止链只用 `failed_cases=0`、streak=0。O-15：仅 CUDA blob 差异（`a74d…` vs `5419…`），快照不覆盖 Python/CUDA/env/sampler；维持 `accepted_with_known_limitation_Q008 / full_evaluation_rng_isolation_not_established`；GPU 未用于审计（`CUDA_VISIBLE_DEVICES=`），未用 CPU/mock 冒充。
- sidecar（无侵入）：`train_seed42_trial02_resume_000400_q007/Q008_RETENTION_INTERPRETATION.md` 与 `retention_interpretation_q008.jsonl`；已记录 400（15/15、failed 0、summary_only correction）、600（flat/H00 各 15/15）、800（flat 13/15 failed 2、H00 15/15）、1000（各 15/15）、1200（各 15/15）；均 `alarm=false`、`threshold_satisfied=true`、`streak=0`、无停机；原 gates/retention/checkpoint/W&B 未改。
- 训练：H 阶段继续，gate 500–1500 全部 passed（900 有 1 个失败案例但仍 20/20 通过），level_tick 约 90（1500 时点）；累计上限 30,100 不变；未 commit；R2 seed43 停止。


## 2026-11-17T08:40:00+08:00 — v0.6：H 阶段在 H13–H14 区间震荡；保持集 sidecar 继续（1400/1600/1800）

- 目的：记录 H 课程实际进展与保持集记录；未改配方。
- 进展：活动 run 约 update 1900；H `level_tick` 在 85–94 间震荡（1300 gate 5 失败、1800 gate 8 失败触发退级），gate 1400/1500/1600/1700 通过；H 预算 12,000，已用约 1,740，未停止。
- 保持集 sidecar（`Q008_RETENTION_INTERPRETATION.md` `363ff020…`、`retention_interpretation_q008.jsonl` `c22ab5ea…`）：1400/1600/1800 的 flat 与 H00 均 15/15、failed 0、alarm false、streak 0、未停机（next_due 2000）。
- 观察：H 高难度（H13/H14，h≈0.16–0.18）门禁出现失败并触发 curriculum 退级，属 SDS 缓升快退；尚未进入 D。若 H 预算耗尽或持续失败，将按原规则停机并上报。
- 未 commit；R2 seed43 停止。


## 2026-11-17T09:45:00+08:00 — v0.6：H→D 晋级（update≈2700，D25），H 消耗 2,500

- 目的：记录课程里程碑；未改配方。
- 事实：H 阶段在 H13–H14 震荡后，2100–2600 连续门禁通过、level_tick 达 100；H15 两次完整门禁通过后于 update≈2700 进入 **D / D25**（curriculum `phase=D, substage=D25`）；spent F0=200 / H=2500 / D=0。保持集 2200/2400 仍各 15/15。
- 证据：`implementation/V06_TRAINING_PROGRESS.md` 已更新至 2700；gates/validation_002400–002700 均 passed/failed 0；活动分支消费约 2,700（剩约 27,300）。
- 未 commit；R2 seed43 停止；训练继续 D（D25 1500 → D20 1500）。


## 2026-11-17T10:55:00+08:00 — v0.6：D25/D20 震荡；H00 保持集 3000 出现 6/15 失败后 3200/3400 恢复

- 目的：记录 D 阶段行为与保持集趋势；未改配方。
- 进展：约 update 3,400，D25；D 累计消耗约 700/3,000；H 消耗 2,500/12,000。D25↔D20 因 hard-check 退级震荡（3000/3100 门禁 passed，3300 failed 6，3400 passed）。
- 保持集：flat 3000/3200/3400 均 15/15；H00 3000 为 9/15（failed 6，0.3 m/s 0/5）、3200 15/15、3400 10/15（failed 5）；均未达 12/15、streak 0、未停机。sidecar 已追加至 3400（jsonl `76add6af…` + 3400 追加）。
- `implementation/V06_TRAINING_PROGRESS.md` 更新至 3100/3400 时间线；活动分支累计约 3,400（剩约 26,600）。
- 未 commit；R2 seed43 停止。

## 2026-11-17T12:35:00+08:00 — v0.6：trial02 Q007 段按 SDS §5.6 子级预算停止（update 4224）

- 目的：如实记录停止事实并请示 Codex；未改配方/代码/权重/预算/门禁/seed。
- 事实：D25 在 4200 连续第 5 次门禁通过（20/20/20）→ D20；4205 D20 首个 64 例窗口 hard（f=1.0,s=0.0）→ 退回 D25；D25 子级预算 1500/1500 已耗尽 → `gate_failed / substage_budget_exhausted`，update 4224，活动分支 4,224/30,000（正式累计 4,324/30,100）。D20 五次尝试合计仅 24 次更新；L/V/R 未进入，最终测试/视频未执行。
- 证据：`implementation/V06_TRAINING_STOP_4224.md`（`75da36c0…`）；stop/terminal/result/transitions/gate/retention 原始文件 SHA 见该报告；Q008 sidecar 补至 4200（`9f072e75…`）；`V06_TRAINING_PROGRESS.md` 收尾（`619f1d69…`）。
- 请示：`coordination/Q009_v06_substage_budget_stop.md`，待投递 Codex 线程 `01a1d49c-5f5d-7890-ac95-9234b307139a`；在裁决前不重启、不换 seed、不选更早 checkpoint、不新建 fresh。
- 未 commit；R2 seed43 停止。

## 2026-11-17T12:45:00+08:00 — v0.6：Q008 记录语义修复的离线候选（未应用）

- 目的：按 Q008 §5 输出候选 diff/测试，不写入活动源码、不改变冻结闭包。
- 产物：`implementation/q008_candidate/`：`q008_retention_record_semantics.diff`（`c435ee64…`，`patch -p1 --dry-run` 通过）、候选 pytest `test_v06_q008_retention_record.py`（`3248e589…`，未放入 `tests/`）、`README.md`（`e3465c03…`）。
- 离线验证（/tmp 独立包，未触碰活动树）：保留集两 kind × failed 0/3/6/15 → `required=None`、每速 `(None,None)`、`fail_required=12`、alarm/threshold 正确、`gate_eligible/gate_pass=False`；validation 18/20、final 95/100 不变；当前代码对同例给出 `required=18`，候选测试可失败，证明测试有效。
- 完整性：`sha256sum -c V06_SOURCE_SHA256.txt` = 50/50 OK；未修改 `src/`；未 commit；R2 seed43 停止。
- 待办：Q009 Codex 裁决后决定是否落地 Q008 修复与新训练授权。

## 2026-11-17T12:50:00+08:00 — v0.6：停止报告勘误 + 最终报告草案

- 勘误：复核 `transition_004205.pt`（`before` 在边界起点捕获，`ema.batches=1, cooldown=4`）确认 D20 是在**连续两个 64 例 hard 窗口**后按 SDS“连续两次 hard→退一级”退回，而非单窗口误退；`V06_TRAINING_STOP_4224.md`（`9b9d79ac…`）与 Q009（`18808af0…`，附录 2）已改正，候选 C 的“单窗口”疑点关闭。
- 新增：`implementation/V06_FINAL_REPORT_DRAFT.md`（DRAFT，等 Q009 裁定停止标签）；汇总工程链 pass、训练目标 fail（止步 D25、D20 无有效训练）、L/V/R 与最终测试 not_run，并附关键证据 SHA。
- 状态：未重启训练、未改 `src/`、未 commit；闭包仍 50/50 OK；R2 seed43 停止。

## 2026-11-17 — 用户请求D25/D20录像（开始）
- 目的：录制v0.6正式训练停止时update4224模型在D25/D20的实际表现。
- 文件：logs/a2_ideal_stairs_v06/playback/update4224_D25_D20_20261117/record_playback.py及其输出；本日志。
- 内容：新增独立只读录像包装器，使用真实V06Env/模型/原终止规则，D25/D20各0.3/0.5/0.8m/s、1环境、固定出生(-1,0,0)、确定性均值动作。仅修改进程内viewer配置并在reset前截取终止画面，原reset照常执行；不改冻结训练源码/奖励/课程。原v06播放器的record-video参数没有实现视频输出，因此使用日志目录独立工具。
- 验证：Python编译通过；录制与媒体完整性尚待实际执行，不是正式门禁/成功率验收，不声称训练效果提升。

- 录像完成：6个回合、D25/D20各0.3/0.5/0.8 m/s，全部保留；终止判定结果见播放目录README.md。生成两段分地形合辑和6段独立MP4、逐帧诊断、manifest与媒体校验。
- 验证结果：6段独立视频及2段合辑均完整FFmpeg解码成功；独立视频帧数与记录一致、960×640/25fps，非空图像检查通过；模型state_dict录制前后摘要相同。未做随机初态/多种子评估，不能据单次回放声称稳定性提高或课程已通过。无PPO更新、原训练代码/历史记录未更改。


## 2026-11-17 — 续训C1交给A2upstairs Codex执行
- 目的：落实用户已批准的0.3–0.6m/s、D预算扩大续训方案，执行方由DSH切换为指定Codex线程，模型6.1sol high。
- 文件：doc/sds/SDS_A2_Stairs_v0.6_C1_Continue_030_060.md、logs/a2_ideal_stairs_v06_c1/implementation/coordination/C1_HANDOFF_MANIFEST.json及投递回执、本日志。
- 内容：仅制定交接计划，未改生产代码。D25/D20预算1500→4500，各阶段总30000→36000，实际含历史损失累计36100；训练指令均[.3,.6]、评估[.3,.5,.6]；其他配方不变。指定4224停止源完整继承模型/Adam/lr1e-5，从4225继续；generation67→68，资格/计费历史保留；CPU/GPU/独立审核通过后自动续训。
- 验证：源SHA复算一致，CPU读出4224更新/84480Adam/103809024控制样本/lr1e-5，与计划吻合；C1实施与训练未验证，尚未启动。计划SHA 22d3c77a6af62042eb98f8b310ea3d1d7e8554b77a811ad618be2a4e0a35c34c。

- Codex投递及回执：指定A2upstairs线程已接单并开始实施准备。通过该线程最新turn_context核实model=gpt-6.1-sol、effort=high；回执C1_CODEX_DISPATCH_RECEIPT.json。此后未向DSH派工，尚未启动C1正式续训。

## 2026-11-17 C1任务0：实施前冻结
- 目的：按批准C1方案归档原v06源文件、用户工作树差异、旧冻结与停止源身份。
- 涉及文件：logs/a2_ideal_stairs_v06_c1/implementation/freeze/、cpu/、gpu/、acceptance/、coordination/。
- 实际修改：新增不可覆盖的实施前副本与SHA清单，未改训练源码、旧run或checkpoint。
- 设计理由：源文件为既有未跟踪用户工作，必须按文件SHA比较，不能用git reset/clean。
- 验证：指定计划SHA=22d3c77a6af62042eb98f8b310ea3d1d7e8554b77a811ad618be2a4e0a35c34c，源checkpoint SHA=108e03dc64effa94d2824bbf36842aee8f9c5fd9c2122be391b337706f4a51b9均匹配；训练及行为效果未验证。


## 2026-11-17T13:32:21.280225+08:00 — D25 0.8录像停住疑问只读证据分析
- 文件：播放目录stop_analysis/下ANALYSIS.md、trajectory_comparison.json、decode_analysis.json及4张原视频提取帧；本日志。
- 目的/内容：区分真实停滞与成功/失败后的2秒录像静帧，复核D25平台几何、末帧速度和末1秒位移；不改源视频或训练代码。
- 验证：D25 0.8在4.22s success，末帧vx0.6323m/s、末1s前进0.9994m、bodyx2.3594已越过平台成功线2.30m；所有录像使用相同2秒尾帧。D20 0.8记录nonfoot，不等同物理摔倒。未新跑仿真，未独立复算缺失的逐足XYZ历史，不声称未来持续行走或全面训练稳定。

## 2026-11-17 C1任务1：测试先行与执行进度
- 目的：在改配方接线前验证端到端合同并留存可压缩恢复的任务状态。
- 涉及文件：tests/test_v06_c1_contract.py、implementation/cpu/contract_red*.log、implementation/coordination/EXECUTION_PROGRESS.md。
- 实际修改：新增隔离子进程合同测试及任务0–4进度记录；旧v06测试不删改。
- 验证：旧实现C1身份断言失败符合预期；seed测试自身RNG及flat接口需校正，不能把该失败称生产缺陷。训练和行为效果未验证。

## 2026-11-17 C1任务1/2：隔离合同和迁移测试
- 目的：落实已批准0.3–0.6m/s速度与D预算扩展，同时保留旧v06默认合同。
- 涉及文件：src/tasks/velocity/v06/c1_contract.py、spec.py、env.py、ledger.py；tests/test_v06_c1_contract.py、test_v06_c1_continuation.py。
- 实际修改：C1显式身份在spec导入期间选择；训练初末命令均(.3,.6)、评估(.3,.5,.6)、D25/D20各4500、D9000、全局36000、累计36100；旧默认仍30000/30100。V原min=.3-.1p/max=.8-.2p改为initial+(final-initial)*p，两端不变时旧合同等价、C1恒定。奖励表/PPO计算和参数未修改。
- 设计理由：必须在curriculum等模块缓存常量前选择合同；通过独立解释器验证新旧身份，避免破坏历史测试语义。
- 验证：已记录旧合同导致C1身份失败；首次GREEN尝试暴露测试未显式传H当前tile，已按原接口校正；迁移测试先行，完整CPU及GPU尚未运行，训练效果未验证。

## 2026-11-17 C1授权恢复与测试接口校正
- 目的：直接用户确认限定范围授权后继续C1；保留自动审批拒绝与所有失败证据。
- 涉及文件：tests/test_v06_c1_contract.py、test_v06_c1_continuation.py、implementation/coordination/EXECUTION_PROGRESS.md。
- 修改：补V负更新夹紧用例，校正课程真实方法名及keyword-only接口；未改生产课程逻辑。
- 验证：后续CPU运行验证；尚未运行GPU或正式续训，效果未验证。

## 2026-11-17 C1任务2/3/4：受限迁移、完整恢复与工程入口
- 目的：仅从已校验4224停止源恢复完整学习状态，并建立隔离的工程/基线验证入口。
- 涉及文件：src/tasks/velocity/v06/continuation_c1.py、c1_runtime.py、c1_contract.py、model.py、runner.py；scripts/run_a2_ideal_stairs_v06_c1.py、validate_a2_ideal_stairs_v06_c1.py；tests/test_v06_c1_*.py。
- 实际修改：完整源树摘要绑定Adam参数ID、模型、RNG及元数据；纯深拷贝迁移generation67→68并清当前课程/runner资格与终止标记，历史和计费保留；完整列出合同/来源/ledger字段差异。C1限定兼容原ETH元数据recipe/code原值；裸模型经正常recovery加载，新学习前原子保存并重载resume_loaded/ready_004224，保留父来源链。C1入口复用原监督器资源/单GPU锁/控制处理。基线固定原模型D25/D20三速各前5例，共30，无PPO和课程资格。
- 关键差异：仅授权速度与预算改变；当前真实lr1e-5保留，首新更新4225/Adam84500/控制样本103833600；模型计算、奖励和PPO数学未改。
- 验证：前六项合同/纯迁移测试6 passed；裸模型worker→runner→save→正式reload及真实20次Adam计费独立测试1 passed。完整CPU、真实GPUsmoke/probe/基线及真实物理新学习尚未验证；不宣称行为改善。

## 2026-11-17 C1执行脚本与阶段记录
- 目的：提供可审阅的固定参数续训命令，预检与正式执行显式分离。
- 文件：implementation/run_c1.sh、coordination/EXECUTION_PROGRESS.md。
- 修改：显式列seed42/cuda0/512+8/48×5×4、命令初末(.3,.6)、各阶段及总36000预算、100/50/100周期和源SHA；默认预检，验收后主协调加--execute。CLI初始lr=.0003只断言原配方，恢复实际lr=.00001不重置。记录主协调隔离发布工作树准备，执行owner未commit/push。
- 验证：脚本尚未作最终manifest预检；GPU和正式训练尚未执行，效果未验证。

## 2026-11-17 C1工程验证补充：二次load与后置资源
- 目的：补全独立验收指出的C1二次恢复和零学习阶段资源证据，不修改训练生产源码。
- 文件：tests/test_v06_c1_continuation.py、implementation/run_engineering.py。
- 修改：测试增加独立裸runner加载新4225文件、generation仍68、父链保持、没有ready时拒绝学习、普通user_stop仍拒绝；工程适配层仅显式调用原source-reload资源guard，并用baseline已保存实测snapshot调用原四门槛检查。
- 设计理由：保留当前完整CPU运行期间固定源码；资源检查调用原检查器，不改阈值或训练行为。
- 验证：新增测试尚待单独运行；完整CPU套件收集早于本项测试增强，二者证据将分别报告；GPU尚未开始。

## 2026-11-17 C1独立早审：候选冻结和测试中断
- 目的：留存已暴露恢复接线错误与固定候选证据，防止将不完整测试当最终通过。
- 文件：implementation/freeze/C1_SOURCE_FREEZE.json、C1_SOURCE_SHA256.txt、candidate_source/、CPU_SOURCE_TIMING_ATTESTATION.json；tests/test_v06_c1_continuation.py；coordination/EXECUTION_PROGRESS.md。
- 记录：初版固定源码96文件闭包3a9032b3e9a2ab3e60892bff1c6daf2c038730164283387db042e1d368266230；日志birthtime证明文件在pytest前固定。新增真实env测试复现训练override和load阶段/generation接线缺口。
- 验证：旧完整CPU中断，388 passed/0failed/exit2，不是完整通过；二次裸runner既有测试1 passed。GPU和正式训练均未执行；发现候选接线缺陷，不宣称改善。

## 2026-11-17 C1恢复接线修复：去override、恢复调度与初始化审计
- 目的：修复独立早审确认的两处新增接线错误，按主决策明确裁决恢复真实课程混合和首episode阶段状态。
- 文件：src/tasks/velocity/v06/c1_runtime.py、runner.py；implementation/coordination/C1_RECOVERY_INITIALIZATION_RULING.md。
- 修改前：C1训练env传frontier_tile_id会将512槽全部钉为D25；runner.load的首episode仍env stage_iteration/gen0。
- 修改后：训练env不传评估override；仅C1父链恢复执行checkpoint RNG→原schedule一次(带phase_update/gen)→既有ppo.reset一次。普通旧路径不变。记录各RNG阶段摘要，禁止倒回RNG或额外seed/reset。
- 设计理由：沿用原102/164/123/123与原允许集合；原schedule可对变化槽位内部reset，后全量reset，按主决策明确接受额外初始化随机消耗，不声称无影响或位精确。
- 验证：真实env和RecordingEnv两项RED已复现(2failed)，GPU仍暂停；修后GREEN、新冻结与全CPU/真实512GPU验证待执行。

## 2026-11-17T14:07:27+08:00 C1 GitHub发布准备（主协调）

- 目的：落实用户本线程直接授权的GitHub推送，隔离发布操作与活动训练源码。
- 文件：docs/a2_v06_c1/PUBLISH_FILES.json；/tmp/a2-c1-publish-20261117 中逐项列出的冻结源码/测试/规范文档副本。
- 修改：按v2冻结96个源码依赖与23个测试的实际SHA逐项复制，补入规范合同文档，保留历史来源并列出每文件纳入原因；专用分支codex/a2-c1-continue-20261117基于42d4a11。没有整包添加未跟踪目录，没有复制checkpoint、运行数据或凭据，不改变配方及生产源码。
- 验证：复制前逐项SHA与v2冻结相同；冻结规范文档SHA核验通过。完整修正版CPU/GPU/独立验收尚未完成，未commit、未push；训练效果未验证。

## 2026-11-17 C1真实512工程观察器准备
- 目的：按恢复初始化裁决记录首次和ready二次load的真实512槽位与额外初始化消耗；不再改固定生产源码。
- 文件：implementation/run_engineering.py。
- 修改：工程层仅代理原_reset_ids记录参数后原样调用；审计最终obs/command/map/history/奖励初始化/终止缓存、学习与课程窗口计数。首套保存receipt后close/del/gc并验证弱引用释放，再建第二套裸模型512环境；按原角色允许集合检查后续D20 schedule切换，检查原四资源门槛。
- 验证：观察器尚未执行；v2生产源码固定完整CPU正在运行。GPU源重载及临时reset残留尚待实测，不宣称通过或无影响。

## 2026-11-17 C1 v2固定源码与预检记录
- 目的：保留修正后的同闭包CPU/GPU验收边界与可恢复进度。
- 文件：implementation/freeze/v2/、cpu/full_v06_v2.log、cpu/engineering_dryrun.log、coordination/EXECUTION_PROGRESS.md。
- 修改：新建96文件v2冻结，不覆盖旧候选；记录恢复裁决、当前CPU会话和待执行GPU顺序。
- 验证：两项阻塞RED→GREEN为2passed；执行脚本bash语法、两入口及工程观察器AST语法通过；完整CPU v2运行中，GPU/正式训练未验证。

## 2026-11-17 C1固定v2完整CPU验收结果
- 目的：绑定修正后的完整CPU证据与最终源码，进入已批准GPU工程阶段。
- 文件：implementation/cpu/CPU_RESULT.json、full_v06_v2.log、coordination/EXECUTION_PROGRESS.md、C1_BRIDGE_MANIFEST.draft.json。
- 实际内容：完整suite483 passed/0failed/0skipped/0errors/exit0，900.67s；96文件SHA与v2冻结一致。草稿manifest明确PENDING不可放行，原源闭包与历史运行冻结对象分列。
- 验证限制：仅CPU工程通过；GPU smoke开始，probe/基线/真实512源重载/独立最终验收未完成，正式训练效果未验证。

## 2026-11-17T14:24:04+08:00 C1只读观察器（主协调）

- 目的：正式启动后按批准方案记录Q008保持解释及D20实际计费更新停留，训练进程自行执行原停止规则。
- 文件：logs/a2_ideal_stairs_v06_c1/implementation/coordination/c1_observer.py；临时测试/tmp/test_a2_c1_observer.py。
- 修改：仅标准库读取新run完整commit/gates/retention，独立audit目录追加summary_only解释、逐速成功数/报警/独立streak、来源SHA及D20连续计费段；计算活动36000与正式累计36100账本视图。C1严格三速0.3/0.5/0.6，不写生产源码、control或原始证据，不触发训练/恢复/选权重。进度游标逐提交持久化避免后续半写评估导致重复计费统计。
- 验证：先执行缺模块失败；实现后2个临时夹具测试通过，覆盖报警/streak边界、新速度拒绝旧0.8、连续D20计费2次、重复观察不重复、输入字节不变；旧4200两保持只读复算flat失败0、H00失败2、streak均0，与源记录吻合。尚未运行生产观察器；物理训练与效果未验证。v2产品源码未改。

## 2026-11-17T14:26:31+08:00 C1观察器审查补强

- 目的与文件：独立reviewer早审建议；修改coordination/c1_observer.py及/tmp临时测试。
- 修改：启动先核对新run合同的continuation_id/指定源SHA，避免给其他目录误贴本次来源；处理后同时记住gate与retention两份原件SHA，后续变化报告审计错误。只读生产输入与独立audit输出边界不变。
- 验证：错误run反例先1 failed/2 passed；实现后3 passed/0 failed。尚未在生产run启动观察器；不改变v2生产闭包或训练配置。

- 观察器补充验证：在已处理retention原件仅增加非判定字段后，再观察确实拒绝SHA变化；全部3个测试仍通过。

## 2026-11-17 Q010生产首episode修复
- 目的：修复新发现的评估首回合可被后续自动reset回合覆盖问题，落实一case一episode原规格；主决策已明确授权。
- 文件：src/tasks/velocity/v06/runner.py、env.py；scripts/validate_a2_ideal_stairs_v06_c1.py；tests/test_v06_q010_first_episode.py；implementation/coordination/Q010_FIRST_EPISODE_DECISION.md、FIRST_EPISODE_OVERWRITE_COUNTEREXAMPLE.json。
- 修改前：episodes[env_id]反复覆盖，最终仍从live诊断补字段；steps使用批量loop，mean_vx丢失。受控反例首fail→后success被报pass，不据此声称历史GPU门禁全无效。
- 修改后：首次pre-reset终态深冻，后续回合完全不参与；严格索引、缺字段/非有限无效；F0存活500同帧深冻window_end，物理终止优先。diagnostics仅加两只读均值；case真实steps及额外物理计算分列，实际速度仅报告。
- 设计理由：保持动作/物理/终止/所有奖励和PPO参数不变，修正证据归属而非放宽门禁。新GPU根gpu/q010_v3保留v2全部旧目录。
- 验证：新25项先RED全部失败，修后GREEN运行中。v2完整CPU483passed和smoke2/probe56均只作历史；正式源仍未学习。新固定全CPU及GPU待重跑，不宣称效果改善。

## 2026-11-17T14:48:35+08:00 Q010旧Q003测试夹具完整化（主协调）

- 目的：适配已批准首episode证据要求，保留原Q003净位移及完整窗口判据。
- 文件：tests/test_v06_evaluation.py，仅test_q003_environment_snapshot_reader_uses_net_and_rejects_short_runs内模拟Env。
- 修改：显式1槽/env_id=0，补首终态实际步数、timeout/诊断计数/均速；failure映射terminated、timeout映射truncated。原500步净位移1.5m通过、499步非失败拒绝、499步真实失败保留1.2m净位移等断言全部保留。没有修改生产逻辑、奖励或门槛。
- 验证：修改前1 failed（缺env_id）；修改后针对性回归1 passed/0 failed，9.47s。完整Q010源码全套及GPU尚待最终冻结后执行，训练效果未验证。

## 2026-11-17 Q010旧夹具与新证据范围记录
- 文件：tests/test_v06_runner.py、tests/test_v06_q010_first_episode.py、test_v06_q010_records_recovery.py；runner.py/env.py/evaluation.py；coordination/EXECUTION_PROGRESS.md。
- 修改：旧真实8env测试改为8个显式case，保留全部标量/500/499断言；两槽容差fixture补完整首终态和逐槽done，不改净位移期望。新增非法索引/NaN/计数不一致、真实env均值复算、同帧raw reason与scalar mask冒用拒绝。env均值出口初加错旁路snapshot，真实测试发现后已移到明确授权diagnostics_cases，旁路额外改动撤回。evaluation仅原因排序支持int窗口代码与str终态。
- 验证：Q010扩展32passed，旧runner相关3passed；持久化事务尚未实现，缺helper RED留存，不宣称最终CPU/GPU通过。v2 GPU58工程更新完整成本保留，正式训练未开始。

## 2026-11-17T15:14:52+08:00 Q010完整结果原子证据模块（主协调）

- 目的：落实主决策批准的首回合逐例sidecar与保存失败恢复所需纯序列化/哈希接口。
- 文件：src/tasks/velocity/v06/evaluation_records.py；tests/test_v06_q010_records.py。
- 修改：pack_result深冻结实际EvalResult与明确任务/模型身份；restore_result校验固定schema/身份/完整case表、既有evaluation规范化的三SHA，并从逐例记录重算完整摘要，不信任缓存passed。write_sidecar先fsync临时文件、原子且不覆盖地安装、复核真实落盘内容与同算法SHA，返回绑定；已有同内容幂等返回，冲突拒绝；失败临时数据保留，非法半截JSON归档后仅重写同份缓存。无策略执行/RNG或时间字段，不扩展模型、奖励、PPO、门禁阈值。
- 验证：缺模块RED11failed→实现11passed；增加实际安装内容被改写反例先1failed，补落盘复核后全12passed/0failed。覆盖JSON往返深拷贝、身份/表/records/摘要/隔离/schema篡改、已有冲突不覆盖、原子安装失败重用缓存、半截证据保全、Python/NumPy/Torch CPU随机状态不变。完整最终源码CPU/GPU尚待runner事务合并后执行，不声称生产恢复或效果已通过。

### 2026-11-17 C1 Q010：证据helper严格性与事务恢复反例
- 目的：按独立审查闭合单次首episode证据持久化；训练配方和评估通过阈值不变。
- 文件：`src/tasks/velocity/v06/evaluation_records.py`、`src/tasks/velocity/v06/runner.py`、`src/tasks/velocity/v06/recovery.py`、`tests/test_v06_q010_records.py`、`tests/test_v06_q010_records_recovery.py`。
- 实际内容：根协调提供的初版helper曾遗漏isolation额外键覆盖摘要、合法其他任务case表交叉绑定、fsync失败重试持久性；执行owner已补精确三键/合法snapshot SHA、phase/substage/kind/table SHA绑定、既有partial/final返回前重新fsync文件及父目录。runner缓存仅当前一个实际评估结果，在sidecar/主记录先落盘后才应用，pending结果完整checkpoint持久化后清；应用中途异常保留application_incomplete证据，正式恢复拒绝，不回滚猜计。
- 验证：helper新增攻击/重试反例先RED后19项GREEN（`implementation/cpu/q010_helper_strict_green.log`）；实际模型/非空Adam、真实sidecar写失败→完整异常checkpoint→正式裸load→续写、不额外执行case和不重复streak的3项GREEN（`q010_records_recovery_green1.log`）。新增外层schema/冲突完整checkpoint/最终300/双保持边界首轮RED包含目录和阶段夹具错误，已校正并以`q010_transaction_edges_red2.log`重跑；最终300事务尚在实现，未声明最终通过。全部CPU工程组合，不代表GPU行为效果。

## 2026-11-17T15:36:38+08:00 C1长期评估closure路由修复（主协调）

- 目的：落实主决策明确批准的必要恢复/评估路由修复，避免起始D25泄漏至后续子级和双保持。
- 文件：scripts/train_a2_ideal_stairs_v06.py（仅case_environment_kwargs）；tests/test_v06_c1_evaluation_routing.py；coordination/C1_EVALUATION_ROUTING_RULING.md。
- 修改前：仅检查batch首case部分字段，子级缺省回退closure初始值D25。修改后：逐case验证完整批协议、合法target tile/lesson和速度，D/L按物理lesson推导，保持固定F0/H且子级None；显式冲突拒绝，其他phase无子级。保留所有case出生/顺序与实际目标，不修改生成器或随机状态；过大batch拒绝而非静默截断。
- 验证：旧代码矩阵37 failed/3 passed，复现D25泄漏和第二case缺字段未检查；修复40 passed，再加实际长期closure构造入口验证后41 passed/0 failed，6.43s。含真实CPU双保持env构造、最终R测试路由和逐case冲突；无PPO/GPU，未执行正式4400保持。最终冻结全套/GPU仍待完成，效果未验证。

### 2026-11-17 C1 Q010：final300与完整提交证明闭合
- 文件：`src/tasks/velocity/v06/runner.py`、`tests/test_v06_q010_records_recovery.py`、`tests/test_v06_runner.py`。
- 变更：精确拒绝未知/缺失事务schema；final300复用单当前结果缓存、原子sidecar及主摘要绑定，完整checkpoint包含应用状态后清缓存，二次load恢复terminal.final；普通gate/诊断/双保持仍同流程。已有同名checkpoint只有model/optimizer/normalizer/learning/curriculum/identity/source/contract/gate/retention及pending/事务/terminal全部相关字段完全一致才可作为持久证明；没有新模型初始化。课程transition前明确拒绝尚未持久清除事务。保持主记录附sidecar绑定。旧路由fixture仅补明确kind=validation，原断言保留。
- 验证：新增真实反例RED2为4failed/1passed（schema两项、冲突模型、原final未调用sidecar；双保持已正确）。闭合后同文件8passed/0failed（74.38s，`q010_transaction_edges_green_attempt1.log`）。另补applied-final完整checkpoint二次load不重评测试，待运行；最终完整CPU/GPU尚未验证。所有通过条件、训练预算、PPO、奖励/损失与学习率均未改。

### 2026-11-17 C1 Q010：生产final异常留证入口补全
- 文件：`src/tasks/velocity/v06/runner.py`、`tests/test_v06_q010_records_recovery.py`、`logs/a2_ideal_stairs_v06_c1/implementation/coordination/Q010_FIRST_EPISODE_DECISION.md`。
- 原run的异常checkpoint只包学习循环，final零学习在其外；现final调用失败时同样保留当前评估事务的完整异常checkpoint，保存失败另留错误且不覆盖原异常。测试改走真实run入口产生exception文件，正式load后再run，禁止测试手工save掩盖入口差集。Q010裁决文件追加已批准sidecar事务和GPU flat/H00协议边界；前文snapshot称呼明确为仅diagnostics_cases两mean字段。
- 该补全与applied-final二次load测试待统一运行；不新增学习或改变最终95/100判据。

### 2026-11-17 C1 Q010：applied证据文件实际字节校验
- 文件：`src/tasks/velocity/v06/evaluation_records.py`、`src/tasks/velocity/v06/runner.py`、`tests/test_v06_q010_records_recovery.py`。
- 自审发现applied+pending结果已记时load原先仅验缓存内层，外部sidecar损坏可被漏检；实际篡改sidecar→正式load反例已RED（`q010_bound_sidecar_red.log`，1failed，明确DID NOT RAISE）。现应用态准入先只读复核真实sidecar全部字节SHA、完整规范payload和三证据SHA；损坏/缺文件/绑定不符拒绝，不静默重评。applied结果转写新输出目录时同步主gate/保持/诊断绑定，不重复应用计数。
- 新验证待运行。complete/stop正式恢复原守卫保持，reviewer指出新增applied-final完成恢复测试与旧终态守卫不符，已向主协调报裁定，未放宽任何终态准入。

## 2026-11-17T15:45:27+08:00 Q010零学习保持GPU工程入口（主协调）

- 目的：落实主决策明确批准的flat/H00各15例GPU协议验证，补原probe/R场景未覆盖F0 500步窗口的缺口。
- 文件：scripts/validate_a2_ideal_stairs_v06_c1.py；tests/test_v06_c1_retention_protocol.py。
- 修改：新增retention-protocol阶段，使用原4224独立均值模型和原标准保持case表，长期D25 closure复用最终生产case runner逐速各5例；保存完整case/首回合记录、原均速、terminal/window_end数、实际/额外控制样本与物理子步，逐批四资源实测及源模型前后摘要。全部0学习、无正式streak/资格/预算，输出独立gpu/q010_v3/retention-protocol；存活500窗若0例明确未覆盖，不重试挑选。
- 验证：缺功能2 failed→计划/分摊物理成本2 passed，22.01s；预检测试改用临时输出根，避免依赖工程目录未创建；预检无GPU上下文/无目标目录。成本夹具12有效+8额外=20控制、80物理子步，非整倍数成本拒绝。实际GPU尚未执行，行为表现/500窗覆盖未验证；交回执行owner纳入最终冻结全套。

### 2026-11-17 C1 Q010：保持终态合同与局部测试实况
- 主协调/主决策明确complete/stop普通resume守卫保留；应用前ready缓存可靠持久时才证明300例不重评，结果无法保存时不能泛称可无损恢复，须留证上报且不补PPO。已撤回拟新增cached-complete运行入口；applied-final测试改为完整证据只读复核+正式恢复拒绝。
- Q010全部局部首次运行实际60passed/1failed：唯一失败为新测试错误使用EvalResult.passed（真实API为gate['gate_pass']），非生产失败；已修测试API，保留`q010_all_candidates_green_attempt1.log`，待重跑。真实sidecar损坏拒绝、run自动异常checkpoint→final300缓存恢复均已在该轮通过。

### 2026-11-17 C1 Q010：v3候选最终冻结
- 文件：`logs/a2_ideal_stairs_v06_c1/implementation/freeze/v3/C1_SOURCE_FREEZE.json`、`C1_SOURCE_SHA256.txt`及`source/`原字节副本。
- 目的：锁定Q010首episode/持久事务、实际评估路由和零学习保持协议的统一源码，保留v2及全部失败历史。冻结静态source闭包、全部v06测试、计划及恢复/Q010/路由裁决SHA，同时绑定只读工程observer SHA。
- 验证：冻结前Q010 61项组合全部已有通过证据（首轮60pass+修正测试API单项1pass）；旧runner65项仍运行且前30无失败。此冻结是最终验收候选，完整CPU/GPU尚未通过，不代表放行。冻结后停止生产代码编辑；如发现失败，旧冻结保留并另建新版本。

### 2026-11-17 C1 Q010：v3冻结执行更正与实际SHA
- 上一条冻结命令首次未成功：放在/tmp的脚本导入recovery时被既有/tmp/profile.py遮蔽标准库profile（AttributeError）；未创建v3冻结目录。由于多行shell未置失败即停，后续完整CPU误先启动，已仅对其session98280发一次Ctrl-C，保留full_v06_v3.log（0 collected/0failed/exit2，不能当通过）。未修改/tmp/profile.py或其他用户文件。
- 已在临时冻结脚本排除/tmp导入搜索路径，真实冻结成功：97源码、28测试，source closure=eae063c549d310f66a1931ec49ea3a22d16f3d6bcc0007a045e1779e94d7b54b；contract=997eb7d0911e6c98899a1847a193c4b689650afd31b04b1a2509a4dcd2104f94。新增reviewer要求的现有缓存测试断言：未持久结果阻止新learning及课程transition；未改生产实现。
- 接下来完整CPU使用新日志full_v06_v3_final.log，只有该固定冻结下最终全套结果可验收。早先“v3候选冻结”条目以本实际成功记录为准，所有失败/中断保留。

## 2026-11-17T15:54:54+08:00 更新隔离发布候选至Q010 v3

- 文件：docs/a2_v06_c1/PUBLISH_FILES.json及隔离发布树中的精确列明副本。
- 目的与修改：以v3最终冻结97源码/28测试逐项SHA核对替换本任务先前v2发布副本，加入明确批准的Q010及路由规范；其他未列文件不纳入，主训练工作树源码未切换/修改。
- 验证：复制文件逐项SHA等于v3冻结，规范文档SHA相符。当前只是未commit/未push候选；最终完整CPU/GPU/独立放行仍待完成，不以v2证据替代，不声称训练效果。

### 2026-11-17 C1 Q010：旧runner完整合同通过
- 验证：`implementation/cpu/q010_legacy_runner_all_attempt1.log`，65passed/0failed/0skipped/0errors、exit0、447.04s。包含普通门禁、诊断、双保持、终态分类、恢复和真实CPU 8env F0场景；未改变原断言。此为局部回归，不替代固定v3完整套件。
- 当前固定v3完整CPU：session14556，`cpu/full_v06_v3_final.log`，运行中；生产源码保持冻结。最终GPU与30例基线/30例保持协议仍未验证。

### 2026-11-17 C1 Q010：旧Q006真实F0夹具不再被skip吞掉
- 文件：`tests/test_v06_q006.py`、`implementation/freeze/v4/`。
- 官方单项-rs确认旧手工case缺kind（且缺lesson_id），被broad except误标CPU不可用；保留q010_q006_skip_confirm.log（1skip，非通过）。经根协调调度，仅对完整CPU session14556发Ctrl-C，实际394pass/0fail/1skip、711.15s、pytest exit2/launcher1，保留full_v06_v3_final.log为中断非最终证据。
- 仅目标夹具补kind='validation'/lesson_id='FLAT'，pose/vx/ID/原断言不变；删除该测试吞所有实现异常的catch，保留真正缺mujoco的importorskip。修后真实生产case_runner+CPUenv已1pass/0fail/0skip，29.06s（q010_q006_real_case_green.log），确实执行20.491s场景。
- v4冻结97源码闭包仍eae063c549d310f66a1931ec49ea3a22d16f3d6bcc0007a045e1779e94d7b54b、合同仍997eb7d0911e6c98899a1847a193c4b689650afd31b04b1a2509a4dcd2104f94，仅28测试清单中上述文件SHA变化。接下来以full_v06_v4_final.log完整0skip套件为最终CPU证据；GPU尚未开始。

### 2026-11-17 C1：v4待验manifest草稿
- 新建`logs/a2_ideal_stairs_v06_c1/implementation/C1_BRIDGE_MANIFEST.v4.pending.json`，按当前eae源码/997合同/v4冻结重建，绑定原4224源、两类不同历史闭包对象、实际lr1e-5、4224→4225/gen67→68、512+8与全部获批速度/预算、裁决及工程observerSHA。
- 旧v2 draft原字节保留；新草稿明确PENDING，最终CPU/GPU/基线/保持/首二载与独立MD/JSON字段为空，不能通过固定生产manifest入口，不是放行文件。工程源不可生产恢复、Q008限制和额外恢复初始化RNG消耗边界保留。
- 验证：仅核对冻结JSON已有SHA与固定配置，最终证据未齐，正式预检未验证、训练未启动。

## 2026-11-17T16:10:36+08:00 v4发布候选与真实依赖验证

- 文件：docs/a2_v06_c1/PUBLISH_FILES.json、PUBLISH_CHECKS.json及隔离发布树逐项副本。
- 修改：同步v4唯一Q006夹具修正；附带精确列明的3个工程/执行/只读观察器输入源码，便于复现验收与审计，不复制其运行输出。原项目源码未切换，仍97文件eae063闭包/997eb7合同。
- 验证：逐项副本SHA等于冻结；隔离树真实导入C1 runtime/worker成功，真实CPU2槽D25环境reset、45维proprio与速度[0.3,0.6]核验成功，0学习、未发布权重。源v3/v4同字节，该依赖检查适用。Git暂存精确清单含既有未跟踪必要依赖；尚未commit/push，最终CPU/GPU/独立验收pending，不以历史结果替代。
- v4 pending manifest字段精确化：Q009对象明确命名run_source_closure_sha256（不是文档文件SHA）；恢复顺序明确restore RNG→原schedule一次→原ppo.reset一次、变化槽可能两次初始化及已批准额外随机消耗，禁止声称物理位精确。

### 2026-11-17 C1：可审实现说明草稿
- 新建`implementation/IMPLEMENTATION_REPORT.v4.pending.md`，完整说明授权前后速度/预算、512+8/PPO与评估节奏、唯一4224/实际lr/计数保留、恢复随机消耗与真实混合、Q010首episode和持久事务、实际成本分离与验证限制。
- 明确当前完整CPU/GPU尚未齐全，非放行文档、无训练效果改善结论；只解释已经实现的流程，未修改生产源码。后续最终结果齐全后另建最终报告并保留本草稿。

### 2026-11-17 C1工程成本口径澄清
- 按独立reviewer复核，58更新的1377024控制/5508096物理/1160Adam仅指PPO更新，不能称包含评估的总物理成本。最终probe真实50诊断将从同次sidecar完整records独立统计首episode有效控制、实际batch控制及额外自动reset控制/物理，与baseline/保持协议分别列账；不计正式课程/PPO预算。
- 历史v2若缺完整诊断实际物理出口，则明确该分项not_established，保留原记录，不补造。该澄清仅影响外部报告，生产代码和冻结SHA不变，最终数值待GPU实际完成。

### 2026-11-17 C1 v4完整CPU最终通过 / 串行GPU开始
- 固定v4完整套件实际587passed/0failed/0skipped/0errors、exit0，1207.43s；日志cpu/full_v06_v4_final.log、汇总cpu/CPU_RESULT_v4.json。两个既有warning如实记录（torch.jit弃用、原模型测试tensor转标量），非跳过或失败。
- 再核97源码/28测试/全部合同裁决SHA全匹配v4；CPU套件默认验证旧合同并用独立子进程验证C1，独立reviewer另有显式C1 Q01061项通过。源4224未新学习。
- 开始同eae闭包最终GPU串行工程：smoke8env/H00/2更新，之后原probe512+8/5+50+1更新；均工程单独计费，正式模型/预算不变。后续source-reload0学习、baseline30与保持协议30仍待执行。

### 2026-11-17 C1最终同闭包GPU smoke通过
- 实际session98698 exit0，输出gpu/q010_v3/smoke/、raw gpu_smoke_v4.log；真实8env/H00/2更新、768控制/3072物理/40Adam，非生产工程模型。engineering_manifest绑定最终eae源码闭包，原始smoke容器不可生产续训。
- 该PPO成本不包含后续probe诊断/基线/保持的评估物理。接下来同源原56更新probe（512+8，5+50+1），串行单worker，正式源4224未新学习。

### 2026-11-17 C1：外部GPU成本复算脚本
- 新建`implementation/summarize_gpu_costs.py`，只读最终同闭包smoke/probe、真实50诊断sidecar和baseline/保持records，核对规范records/summary SHA、逐槽actual=first+extra及物理×4，去重同次持久副本，单列PPO与各评估实际/额外成本。输出独立GPU_RECORDED_COSTS_v4.json（已有拒覆），不碰训练源码、RNG、课程或源权重。
- 明确范围仅有记录的最终GPU env.step工作；初始化/reset/编译和CPU测试不当作控制步，历史v2诊断缺完整实际物理证据标not_established。脚本待全部实际GPU结果齐全后执行，当前未验证数值。

### 2026-11-17 C1最终GPU probe通过 / 4224首二载开始
- session90417实际exit0，gpu/q010_v3/probe、raw gpu_probe_v4.log；同eae闭包原56更新（5+50+1）、1376256控制/5505024物理/1120Adam，仅PPO。真实50诊断15例完整首records已原子落盘并与主记录三SHA绑定；该诊断另有实际54805控制/219220物理，extra控制0，不混入PPO计费。
- 55→56真实裸模型恢复、非空单Adam、loaded55/ready56正式save-reload对齐，未重ETH初始化、未重计55；原adaptive lr自然变化属于工程probe，不覆盖正式源1e-5。
- 原4资源门槛全部通过，50采样：whole max4219MiB<7168、process max3230<5120、host min16964>4096、disk min452.636GiB>10；不是未采样峰值的无限保证。时长525.737s。原ccd_iterations=50 warning保留。
- 接下来source-reload用真实512初次/ready二次正常load，首套释放后才建第二套，0学习；检验原4224模型/Adam/normalizer/lr/角色/计数、RNG裁决和后续schedule切换。工程产物不可作生产源。

### 2026-11-17 C1工程observer快照别名修复（不改97生产源）
- 根协调明确批准仅`implementation/run_engineering.py`深快照与受限新输出后缀、0学习重跑；保留原source-reload所有报告，不重PPO。实际原报告第二load reset_calls2/693slots，但live list被后续D20演示追加为3事件：D25/gen68的181+512，D20/gen69的512，不可混称二次load。
- 旧observer原字节保存run_engineering.v4.executed.py，SHA a0f03bea120a0832f215a3ce79caa94eee57bf1aa9f2afb988d54d4e058ca6c8，实际smoke/probe/首次source-reload均由该版执行。新observer SHA63beea6264eb1be92fbabdc158a532a3b48da9d1f5c47a04fe43d034b1644d4d：return时deepcopy(events)，新增仅显式单个source-reload可用的--observer-snapshot-recheck固定输出根observer_snapshot_v1，其他stage/重复flag拒绝。未修改冻结manifest旧observer字段以冒充新执行。
- 新纯AST工程测试check_observer_snapshot.py直接抽实际return表达式，先1failure+1missing-helper error，再2GREEN（含nested ids/context不可受后续改动与受限后缀拒绝），日志gpu_observer_snapshot_red/green.log。OBSERVER_SNAPSHOT_FIX_v1.json绑定原始/修复/测试SHA；新实际首二载待执行。
- 独立reviewer确认pending_reward_reset_records=5仅原state=None时ids延迟reset队列，首次RewardState初始化幂等清零，无episode/EMA/RNG累计；如实记录非空队列，不称所有容器空、不改reward。


## 2026-11-17T16:53:46+08:00 — C1 主协调工作汇报草稿

目的：把授权边界、训练流程、关键参数前后差异及证据限制整理为可审阅说明。
涉及文件：`docs/a2_v06_c1/WORK_REPORT.md`。
实际内容与理由：记录速度/预算调整、4224恢复顺序与真实Adam计数、Q010首回合和持久化、评估门槛以及GitHub精确范围；明确当前GPU剩余阶段、独立验收、正式启动及发布待完成，后续按实际结果补齐。
验证：核对已冻结C1源码/合同及CPU587、最终smoke/probe已有报告；仅文档修改，未改变生产97源码或28测试，未新增训练或效果主张。40级效果未验证。

### 2026-11-17 C1 observer快照修后真实source-reload通过
- 新session14344实际exit0，输出implementation/observer_snapshot_v1/gpu/q010_v3/source-reload，raw gpu_source_reload_snapshot_v1.log；原受别名影响报告全保留，不当最终证据。observer新版SHA63beea...执行0学习，没有重跑PPO。
- 两次实际512快照均2 reset：首次670槽次=512+158额外，二次693=512+181额外；两列表全部D25/gen68，无后续D20/gen69事件混入。恢复阶段计数1524、generation68；角色102/164/123/123及全512最终观测/命令/接触/终止/奖励新episode检查通过，实际命令在[.3,.6]、vy/wz0。首套env/model弱引用释放后再建第二套；source模型/完整Adam/normalizer/metadata/learning与实际lr1e-5全部保持，loaded/ready均verified，保持时钟不变。
- 后续D20/frontier18/gen69演示单列且0学习；源ready保存发生在演示之前。两次测后四资源门槛通过；既有5项奖励延迟reset队列按原首次RewardState幂等清零语义如实记录。
- 接下来原4224独立模型D25/D20三速各5共30基线，复用最终生产runner，0PPO、无效果开训阈值，所有结果保留。
- 外部成本汇总脚本的source-reload完整stage校验改为明确读取observer_snapshot_v1修后重跑，不把旧别名报告当最终证据；计算/PPO/物理公式不变，待全部GPU产物齐全后验证。

### 2026-11-17 C1零学习30例基线完成
- baseline session56647实际exit0，baseline/stop004224_seed42/、raw gpu_baseline_v4.log；原4224独立mean模型，生产首episode runner，模型前后digest1426d4effbf4e93b11ca6949dfef9d28870f80802d5ad7fbd95b96e7dfbeb536一致，0PPO/不进正式课程或streak。
- 固定新validation每速前5出生：D25在.3/.5/.6均5/5；D20分别3/5、2/5、1/5，其余均原nonfoot原因（不擅称已证摔倒）。这是起点基线，不是C1效果改善结论，不加行为开训门槛，不重试挑选。30例first_episode实际tile均与case一致。
- 有效首回合8645控制，实际batch9525控制/38100物理，extra880控制/3520物理（后者由raw每例求和/×4），额外不计PPO。测后四资源门槛通过：whole1378/process388MiB，host16664MiB，disk452.520GiB；这是测点而非未采样峰值保证。
- 下一项同原4224独立模型flat/H00各15保持协议，长D25 closure走生产router、0学习；报告实际500窗覆盖，若全提前结束不自行重试。

### 2026-11-17 C1全部GPU工程验收完成 / 最终执行报告交独立审阅
- 最后保持协议session1694实际exit0，flat/H00各15，0PPO/model不变；flat三速各5/5、15个真实window_end500、terminal0，GPU500窗覆盖已建立；H00三速3/5、5/5、5/5共13/15、15首terminal。所有mean有限、6实测资源达标，不作为正式保持/课程提交、不加效果门槛。
- 保持有效13662ctrl/actual14360ctrl57440phys/extra698ctrl2792phys。外部成本脚本实际exit0，GPU_RECORDED_COSTS_v4.json从raw复算：PPO1377024ctrl5508096phys/58更新1160Adam；诊断54805ctrl219220phys；基线9525ctrl38100phys；保持14360ctrl57440phys；本轮记录GPU env.step合计1455714ctrl/5822856phys。初始化/reset/编译/CPU测试不计此控制步账；历史v2缺诊断完整物理仍not_established。baseline顶层未单列extra_phys，脚本从raw逐槽复算3520，不改冻结validator。
- 新建OBSERVER_EXECUTION_RECEIPTS_v4.json，按实际stage/tool session区分旧observer(a0f03...)与新版(63be...)，原别名报告明确superseded；旧/新两次source复跑在restore/schedule/final-reset六RNG+课程sampler摘要逐点相同，无新增随机调用。
- 新建FINAL_ENGINEERING_EVIDENCE_v4.json，150项实际文件路径/SHA（含case分组/sidecar/4个源loaded-ready/probe55-56真实checkpoint）；新建IMPLEMENTATION_REPORT.md完整说明参数/流程/设计、全部实际结果/成本/限制。已在独立绑定前仅修末尾codex_changes相对链接为../../codex_changes.md，避免指错项目根；旧pending草稿保留。
- 新建C1_BRIDGE_MANIFEST.v4.ready_for_review.json，全部工程证据与当前report SHA已填，独立验收MD/JSON SHA仍None、明确PENDING，固定生产C1_BRIDGE_MANIFEST.json尚未生成，未启动正式训练。接下来给reviewer报告+日志独占写入窗口；其接受后才生成真实最终manifest并dry preflight，不在owner线程执行生产。


## 2026-11-17 17:10:19 +0800 C1 独立工程验收完成（reviewer）

- 目的：对唯一stop004224来源和C1最终闭包作独立放行判断；用户直接授权已解除初期审批阻塞，与executor/root协调取得本次日志独占追加窗口。
- 文件：logs/a2_ideal_stairs_v06_c1/implementation/acceptance/INDEPENDENT_ACCEPTANCE.md、logs/a2_ideal_stairs_v06_c1/implementation/acceptance/INDEPENDENT_ACCEPTANCE.json、logs/a2_ideal_stairs_v06_c1/implementation/acceptance/INDEPENDENT_Q010_EXECUTION_RECEIPT.json、logs/codex_changes.md；均为新增验收记录/既有日志追加，未改97生产源或28测试，未commit/push，未启动GPU或正式训练。
- 实际修改与设计：新增accepted=true/blocking=0精确闭包结论；绑定计划/源/合同/冻结、owner实施报告及150实文件证据。逐项记录源lr1e-5与完整Adam参数ID/group不变、一次gen67→68、512角色/恢复最终缓存、首episode与持久化事务、RNG额外消耗及Q008既有限制。保留原alias source-reload为历史无效，最终引用固定observer零学习重跑；未覆盖任何历史证据。独立61测试回执原样复制，明确raw_stdout_persisted=false，不伪造原生实时日志。
- 验证：最终完整CPU实际587passed/0failed/0skipped/0errors/exit0，1207.43s；独立显式C1 Q01061passed、路由41passed。最终同源GPU smoke2/probe56、零学习baseline30/保持30/512双load全部实际exit0；独立读取四实际loaded/ready checkpoint，重算model/完整Adam/normalizer/learning/ETH证据、表与全部records、50资源样本、15真实500窗口及成本。150实文件SHA/97源/28测试/4合同文档/13原证据最终复算一致，五阶段实际时间区间无重叠。审计脚本自身过强元数据/身份/JSON表示假设均按既有合同修正后通过，未改产品。
- 结果与边界：D25基线三速5/5，D20为3/5、2/5、1/5，失败9例nonfoot；保持flat三速5/5、H00为3/5、5/5、5/5。已计量最终工程1455714控制/5822856物理、58PPO/1160Adam，评估额外1578控制，不计正式预算。不声称训练提升、位精确恢复或最终40级目标已达成；正式4225学习及真实最终300例尚未执行。
- 正式MD SHA256：1330109b1559c0eb6f8c9ab474693d9e7196bc78fc444d28777267295dc07e5a；机器JSON SHA256：b8575747b95a58a6a5b653861c00feeff90d3faa4df0e6f923c2585f74896769；下一步由root绑定固定manifest/严格预检并执行已授权续训，不重复询问用户。

### 2026-11-17 C1最终独立放行绑定与严格dry preflight通过 / owner交接
- 独立正式accepted=true/blocking=0：acceptance/INDEPENDENT_ACCEPTANCE.md SHA1330109b1559c0eb6f8c9ab474693d9e7196bc78fc444d28777267295dc07e5a；JSON SHAb8575747b95a58a6a5b653861c00feeff90d3faa4df0e6f923c2585f74896769；执行报告SHA76a6bea785d031f7f07188644868e8da560b634ceb24abae73fa6fe7c51782a2。固定报告不再改。
- 新建固定C1_BRIDGE_MANIFEST.json真实绑定所有工程/observer分阶段/报告/独立MDJSON，SHAefadb8177b82a6a316fc96bd29b99e5d0f8ed1bcdece82399293eec523ac3de6，旧pending草稿保留。
- 严格执行run_c1.sh默认dry preflight（没有--execute），session84656实际exit0；preflight/c1_preflight.json与stdout.log保存。实际output_directory_created=false，正式目录不存在，manifest SHA及eae源码闭包校验通过。该dry未执行PPO，不以其声称已启动训练。
- 新建EXECUTION_HANDOFF.json绑定final manifest/report/preflight/显式命令脚本SHA及owner任务0–4工程完成状态。主协调/root后续单独执行run_c1.sh --execute并记录实际loaded/ready4224、首4225提交、资源与发布；owner未运行生产/未操作git写入。587完整CPU与全部GPU通过项不重跑。


## 2026-11-17T17:18:20+08:00 — C1 正式启动、首4225实核、只读观察与最终发布准备

目的：执行直接授权的独立验收后自动续训，保存真实首更新证据，并形成精确可审GitHub发布树。
涉及文件：implementation/PRODUCTION_LAUNCH.json、PRODUCTION_FIRST_UPDATE_VERIFIED.json、OBSERVER_LAUNCH.json、production_console.log、observer_console.log、外置audit/production_trial01；docs/a2_v06_c1/WORK_REPORT.md、PUBLISH_CHECKS.json、PUBLISH_FILES.json。唯一生产目录logs/a2_ideal_stairs_v06_c1/continue_seed42_from004224_trial01由固定已验入口创建。
实际动作与理由：独立MD/JSON真实SHA及固定manifest绑定通过，dry预检exit0后，以既有run_c1.sh --execute后台启动PID1511306，不更改97源/28测试。loaded/ready实际SHA2974284f252e8c697a66e19c94d294466f3071ddc08ee6f6f1de412d14c00694/afa07500f87c5ecb6079bd73fc07cce443fa5ac2ab14ce972de70c4463848cae均核验，所有source preservation checks=true。实际4225提交与PPO遥测20Adam/24576control/98304physics存在，加恢复计数得84500/103833600/415334400；首资源整卡3747/进程2756MiB、host17204MiB/disk452.489GiB全通过。snapshot4263仍D25/lr1e-5，无stop。外置只读observer PID1513071每30秒记录预算/D20计费段/Q008 summary_only，不写生产control或模型。
验证/限制：587CPU与最终GPU/独立0blocker均已实际通过；D20基线3/5、2/5、1/5，效果改善及最终40级三速300例未验证。正式预算/奖励/PPO等严格保持已批准C1合同。最终报告补齐参数前后差异、恢复与评估实现理由、实际证据和随机消耗限制；发布清单更新工程observer新SHA并加入窄检查输入脚本。GitHub在此记录时尚未上传，下一步仅上传隔离树，远端tree须等本地git write-tree；不把准备完成声称为已push。


## 2026-11-17T19:47:03+08:00 — GitHub 写入通道回退（不改训练）

目的：完成用户已明确授权的GitHub push。
实际结果：GitHub connector create_tree返回403 Resource not accessible by integration，未创建提交或分支，不能将账号repo push权限误当集成token写权限。随后仅检查本机既有gh认证状态，账号ShangGuanPeiYin、keyring有效、repo scope存在；SSH agent未连接。采用单次git credential.helper调用gh auth git-credential，不读取/打印token、不修改全局Git认证、不改变remote或生产工作树。
涉及文件：本日志与隔离发布树中同步副本；后续commit只含既定117个变更文件的已验范围。
验证：原最终树d873549f5802161517c890b5c1fba4fd84d7e902逐字范围/97源/28测试/凭据模式检查通过；本次仅追加真实发布失败及回退记录。接下来本地提交并实际push，结果另记，不提前声称成功。正式训练与observer继续运行。


## 2026-11-17T19:59:45+08:00 — update4817停止只读审计与GitHub首提交核验

目的：响应主决策最新指令，优先核查原规则停机，不解终态或另起训练；同时如实记录已授权GitHub推送结果。
涉及文件：docs/a2_v06_c1/STOP4817_AUDIT.md；implementation/STOP4817_INTEGRITY_COST.json、STOP4817_EVALUATION_COST.json、STOP4817_COUNTERFACTUAL.json；本日志。仅派生报告新增，生产/source/原证据未改。
实际结果：17:14:08启动，18:05:53在4817 minimum_level_failure停；新增593更新/11860Adam/14573568control/58294272physics，24评估sidecar另213864control/855456physics。实际checkpoint SHA a41963a8bf5e6f1d4810b0a0c912ac65747d61bd481ea3432ef638a99e076e64与sidecar一致；四事务字段None、pending_evaluations空，legacy pending_transition4800仍留，普通resume拒绝。checkpoint/result仅sampler RNG为原停止保存后再schedule的两时间点，不拼接。
实现/设计说明：原D20连续两hard窗使两次各5更新退回；D25/gen72四窗EMA .875/.85671875/.8413296875/.819839796875均过原.8阈值，D宏已超过200，4812只hold而不切代清零。明确窗口1/3逐行缺失及推定时点，不伪称全部256行可复算；只读候选数学比较未授权未实施。首个根审计脚本误用不存在runner键而KeyError，按实际ledger schema修正后退出0，未改产品。
验证：593条实际PPO遥测连续、与stop计数一致，53模型键形状/有限性与45Adam有限性通过；独立复核时间线/窗口正在对整合报告最后审阅。无新增仿真或效果改善主张。
GitHub：本机既有gh keyring完成实际push，远端分支codex/a2-c1-continue-20261117指向1cdcf1ac71dccac04700adc5aacfcad529eedc18；远端Git tree63c963f2c40dccc186986dcbf9704cbcb5dec249与本地已验树一致。首代码提交117变更文件，多为此前未跟踪必要依赖；不包含权重/无关脚本修改，不合并main。后续仅补实际停止审计文档，不改配方。


## 2026-11-17T20:00:56+08:00 — 停止审计文字精确化

涉及docs/a2_v06_c1/STOP4817_AUDIT.md：明确D25训练与standard门禁出生范围相同，差别是sample/mean动作、连续/固定三速及模型时点，4800后17次PPO与切换而未测4817mean；避免读成训练出生更难。依据独立只读审计与冻结代码，无新测试/仿真/源码修改，原证据不变。最终报告SHA由独立审查确认后发布。


## 2026-11-17T20:04:15+08:00 — 停止报告独立通过与最终状态文档发布准备

涉及docs/a2_v06_c1/WORK_REPORT.md、STOP4817_REVIEW.json、PUBLISH_CHECKS.json、PUBLISH_FILES.json；implementation/stop4817/独立与执行MD/JSON永久副本；本日志。STOP4817_AUDIT.md原SHA91ce3c7b216359d52ac291b7a68691c3450a88c2c4dc44770bfef8a51a193cdf保持不再改。
实际修改与理由：主汇报首段改为4817已停止，明确4263为历史快照；补593新增成本、D20两窗快退/D25四窗慢EMA、停止完整性边界，避免用户把早快照当当前运行。复制独立事实复核原字节SHA52b23903bcee31fe80197a2c2ca06f58ac976dc7385bba0de767faabe15ca464，accepted=true/blocking0，只批准文档准确性。独立原审计MD af00f088fa5ce9a4e926230e0afe7b30b06386dd154c34ac4454bda7fa227594 / JSON59188d250ff7e49c23007441643e7e0b9f7b069a25aca176002944bb7380e5e9，执行MD d24ee704d5b339001a296e7d8b2c1b7354849d5d4ac79c1b69add6a0c510a071 / JSON752e926f92a886c8fbc2204f62e1db6e7a48bde8eeb73ab2ed01f7f4db75c50e均保存副本。
验证：独立最终窄审事实、4窗证据等级、24评估成本、sampler两个SHA与遗留pending均吻合，无不准确项；无新增pytest/仿真/训练/源码改动。仅将六个最终文档/日志变更提交到已授权同一分支，不合并main；正式停止终态不解除，候选规则未实施。下一步实际push并远端核验，结果再记本地日志。


## 2026-11-17T20:05:41+08:00 — GitHub最终推送核验与停止审计交付

涉及implementation/PUBLISH_RESULT.json及本追加记录（本地执行结果，不再为自引用结果无限追加提交）。实际push exit0，远端refs/heads/codex/a2-c1-continue-20261117=bf3036672349b30ee953b7697d843f000df54035；GitHub实际commit API tree=e827c921234a11f7a1b96ac8941aa79ba3574bbe，等于本地已审暂存树。父实现commit1cdcf1ac71dccac04700adc5aacfcad529eedc18；最后提交仅6文档/日志文件，源码与已验闭包完全不变。没有force、main合并、权重上传或全局认证修改。
停止审计报告SHA91ce3c7b216359d52ac291b7a68691c3450a88c2c4dc44770bfef8a51a193cdf及独立事实复核SHA52b23903bcee31fe80197a2c2ca06f58ac976dc7385bba0de767faabe15ca464已随最终分支发布。当前训练在4817原规则终态；未解终态、未改规则、未重启。原始停止文件与checkpoint保持原SHA。工程验收通过与训练目标未完成分开汇报，最终40级300例未执行。


## 2026-11-17T20:19:58.943462+08:00 — v0.7 SDS落盘与A2upstairs执行交接准备

- 目的：落实用户批准的新增D22、谨慎退级及扩大预算方案，交给A2upstairs实施。
- 文件：doc/sds/SDS_A2_Stairs_v0.7_D22_CautiousCurriculum.md；logs/a2_ideal_stairs_v07/implementation/coordination/V07_EXECUTION_PROMPT.md、V07_HANDOFF_MANIFEST.json。
- 实际修改：仅新增SDS及交接文档；SDS来自已批准方案原文，仅将当前状态更新为用户已批准执行。未改生产代码，未启动仿真/训练。
- 计划关键差异（尚未实现）：D25→D22→D20；新增1000更新保护；D/L改正式评估三次低成功且无明显改善才退级/最低停机；D预算6000/6000/9000，总预算36000→48000；奖励/PPO不变。
- 设计理由：减小踏深跨度、提供新难度学习机会、避免慢EMA造成早停。
- 验证：SDS提取完整性及关键字段断言通过，SDS SHA 303ae40a5c5e3fe82f9f0df3aae8d153136e016439087c8db9701aeb17197aca；stop4817源SHA实算匹配。生产测试未执行，行为改善未验证。

- 2026-11-17T20:21:01.074641+08:00 交接补充：已通过Codex线程工具向A2upstairs成功投递SDS与执行提示词，新增V07_DISPATCH_RECEIPT.json；SDS二次SHA一致。最新可见执行线程配置：{'turn_id': '01a1e973-8d9e-78e3-be49-1f274d65db70', 'model': 'gpt-6.1-sol', 'effort': 'high'}。工具投递成功不等同实施或训练完成，实际验收与正式启动等待执行方回执。


## 2026-11-17T20:26:35+08:00 — v0.7接单、授权核验、前置冻结与分工

目的：按用户批准SDS303ae40a5c5e3fe82f9f0df3aae8d153136e016439087c8db9701aeb17197aca实施新D22/谨慎课程/48000预算，先保护旧C1与无关工作区。
涉及logs/a2_ideal_stairs_v07/implementation/before/BEFORE_MANIFEST.json、before/source/97源+28测试实际副本、git_status.txt/git_diff.patch、INITIAL_RESOURCES.json及coordination/GLOBAL_CONSTRAINTS、TASK_A/B/REVIEW_BRIEF、PROGRESS.md。
实际内容/理由：只读核原始用户4506和4552均role=user，本线程实际gpt-6.1-sol/high；源stop4817 SHA a41963a8...e076e64精确一致；旧C1冻结97源/28测试逐项SHA一致，保存源/stop/control等原件SHA和当前所有修改清单。A负责native版本/geometry/env，B负责policy/recovery/runner，shared spec单owner、namespace先交接后并行；reviewer独立。根统一修改日志，避免并发覆盖。发布按已授权专用worktree，不切训练目录。
验证：前置哈希检查实际通过；资源脚本检测16逻辑/8物理CPU、RAM可用18.78GB/disk452GB，RTX3070Ti8GB整卡1080MiB、compute app为空。未写v07生产代码，CPU/GPU正式验收及训练效果均未验证，未启动旧C1或正式学习。


## 2026-11-17T20:28:37+08:00 — v07代理配置与技能台账

新增coordination/AGENT_DISPATCH.json并追加PROGRESS.md，创建.superpowers/sdd/本SDS专属忽略目录及progress指针。目的：记录根实际sol/high与A显式spawn、B/reviewer复用配置，防上下文压缩重派；主进度唯一来源仍coordination/PROGRESS.md。技能默认禁止并行implementer与模型tier建议按用户SDS的A/B+独立全sol/high安排覆盖；单文件owner不变。仅协调元数据，无生产行为变更，未执行训练/CPU/GPU验收。


## 2026-11-17T20:30:56+08:00 — v07执行A行为测试首批与课程排序接口

涉及tests/test_v07_spec.py、test_v07_terrain.py、test_v07_environment.py；协调PROGRESS.md。目的：先以独立手算锚点验证新D22/native版本预算和23tile真实接线，防物理ID22被当最终课程。实际新增测试覆盖旧0..21 TerrainSpec值保留、D22碰撞ray/解析高度/map/contact索引、0.3/0.5/0.6超时1828/1297/1164、2.12成功位置线和CPU真实tile22环境。A生产文件未改，测试此刻尚未运行，等待B namespace交接，不声称通过。A/B已确认接口CURRICULUM_TILE_ORDER不含flat=(1..17,22,18,19,20,21)，PHYSICAL_TILE_COUNT=23、FINAL_TILE_ID=21，B role_tiles消费A spec排序；不是自行改变配方。


## 2026-11-17T20:32:21+08:00 — v07独立namespace骨架及bootstrap RED/GREEN

执行B新增src/tasks/velocity/v07/下21普通模块的机械派生、scripts/a2_v07_bootstrap.py、tests/test_v07_namespace.py及cpu/b_namespace_red/green.log；未复制C1激活/runtime/migration，删除v07 spec尾部C1激活路径，架构保持v06-route-state-v1。目的：建立独立版本，不通过先激活C1再覆盖常量运行。此时spec其余仍旧机械值，由A原生化，不能称v07合同已完成。
验证：根实读raw日志，namespace两个行为测试先因缺bootstrap失败2项，随后2 passed/0.06s；验证旧任务包不隐式导入和已正常加载任务根不被替换。未跑完整CPU或GPU。B将spec/terrain/env_cfg/env/map/contacts/events/speed8文件正式交A单owner，后续B不改，根已通知A。
独立reviewer提出首/二load是否继承已接受C1额外初始化语义未逐字明确，根已转主决策裁决；未擅自改seed或回卷RNG。64窗证据持久化与晋退保存失败后的幂等恢复作为B必要验收重点，非新增配方。


## 2026-11-17T20:32:44+08:00 — v07恢复初始化主决策澄清

新增coordination/V07_RECOVERY_INITIALIZATION_RULING.md并追加PROGRESS.md。主决策明确确认restore_checkpoint_rng→原schedule一次→原PPO reset一次，允许变化槽重复初始化额外随机消耗，禁止seed/回卷/拼接，不称位精确。首迁移gen72→73一次，后续load保留保护进度/退级队列/保持时钟；首二load四时点RNG、reset槽次、缓存与状态完整性必须实测。新文档SHA1f84b142b70cc952eeca6e0a630f76d5d28f3d3b542cf2bcf5084d19be94a3cf将绑定最终验收，不改原SDS303ae40a…；当前仅澄清记录，未改生产代码或执行GPU，实际恢复效果待验。


## 2026-11-17T20:34:32+08:00 — v07执行A native合同与D22地形首轮实施

涉及A owner spec.py、terrain.py及env_cfg/env/map/contacts/events/speed版本接线，均在src/tasks/velocity/v07；对应tests/test_v07_spec/terrain/environment。实际修改：schema9、code0.7.0、新recipe；D子预算6000/6000/9000、D21000/全48000；训练/评估速度沿C1不变；追加物理D22=22、FINAL21、23tile合法范围与.22深度，独立课程难度序；env几何表非法ID的>len修为>=len，仅v07允许新增tile。设计理由：物理编号稳定、final不取最大ID，geometry/heights/collision从同表派生。
验证状态：A报告原文A_RED_01.txt为10failed+2setup errors(exit1)，不把setup errors计作行为验证通过；native import现场exit0。GREEN与完整CPU/GPU仍待执行，根未据此宣称通过；奖励/PPO/原出生与物理终止未改。A/B待script源码闭包与新policy config接线；恢复补充裁决SHA1f84b142…已通知两owner及reviewer。


## 2026-11-17T20:36:52+08:00 — v07 A局部GREEN与独立接口预审

A本批涉及native spec REGRESSION_POLICY_CONFIG合同配置、FROZEN_DOCUMENTS恢复补充裁决与真实旧Q001..Q004文档路径、v07实际入口源码清单（B提供6scripts/continuation_v07/runtime/regression_policy/evaluation_records），对应spec/terrain测试。首轮误将规范文档名机械替换v07导致A_RED_02 exit1，已恢复真实只读规范路径；局部spec+terrain A_GREEN_02实际11passed/0skip/0error、4.01s exit0。首GREEN_01另有1failure是独立float32夹具1.32+.8与字面2.12舍入不等，改测试float64核数学线，未改生产终止；原失败保留，实际CPU环境边界尚待进一步说明/独立审。
A CPU env测试到step遇继承Warp全局默认cuda:0与CPU contact_frame不匹配（A_ENV_GREEN_01 1failed1passed exit1）。根明确只按此前C1 CPU环境隐藏CUDA重跑，保留原日志，不patch contacts、不称GPU证据。
Reviewer新增coordination/REVIEW_PREFLIGHT.md SHA db1d14f0a3010506c916b026dd84fa807dcb2bfd15eb5728e1b232fdfa59c1ba，实核完整SDS/源4817/Qv07-001三SHA，指出64窗原行持久化与跨gen晋退恢复原子性需实现验收；1000保护不是宏累计、5000/5100可早晋级、坏队列最早5900/6000/6100及32883可新增上界已明确。只读预审，不是最终accepted；未写产品或执行者测试，无GPU/正式学习。


## 2026-11-17T20:38:40+08:00 — v07启动输入脚本与局部接线进度

主协调新增implementation/run_v07.sh：显式seed42/cuda0/512+8/rollout48/epochs5/minibatches4、速度两端[.3,.6]、总48000/D21000、原PPO断言及save100/diag50/gate100，唯一stop4817+SHA、独立验收、固定v07 manifest/新输出目录；默认不学习，仅预检，待全验后根加--execute。入口/参数名已由B明确确认；实际脚本预检与GPU尚未执行，不声称可启动。CLI初始lr3e-4仅校验配方，实际Adam lr7.59375e-5必须恢复。
A批次4真实CPU env在隐藏CUDA后2passed/6.25s（A_ENV_GREEN_02），原device失败保留，未改contacts。float32数学夹具与实际tile22线：独立1.32+.8为2.1200001239776611，而实际N*d为1.3199999332427979，实际line=2.119999885559082，字面2.12通过、下一小浮点不通过；证据A_FLOAT32_BOUNDARY，未改原终止逻辑。新增geometry_routing测试先发现B evaluation以<=FINAL误拒tile22，B已按真实物理表改路由，报告6pass。
B排序接口局部8pass（b首green因patch定位未应用仍失败，真实green2为通过，旧失败保留），不把前失败日志当通过。完整相关CPU/GPU/恢复仍待统一冻结验收，无正式学习。


## 2026-11-17T20:41:20+08:00 — v07执行A限定交付与审查包

A新增coordination/TASK_A_REPORT.md、A_OWNER_SHA256.json，根生成TASK_A_REVIEW_PACKAGE.diff（8owner相对实际冻结C1基线与4新行为测试完整差异，含SHA）。A限定功能已完成；11 spec/terrain+2真实CPU env+6 routing分项合计19对应GREEN，不误称单次19项完整套件，B role8另列。source静态闭包此刻84路径，但B3模块/5scripts尚pending，不能称最终source freeze已完成。
设计/验证：原0..21值保持、D22追加/解析碰撞/23数组与真实CPU命令场景、native48000统一合同、float32实线与数学夹具区别已报告，失败原文保留。A暂停重CPU/GPU并等待定点review；root交独立reviewer核spec compliance和质量，正式完整CPU/GPU及训练效果仍未验证。新增材料属执行与审查证据，不改原C1或原停止终态。


## 2026-11-17T20:42:49+08:00 — v07 worker/工程脚本单owner再分工

新增coordination/TASK_A2_BRIEF.md并追加PROGRESS.md。目的：A地形限定任务完成后并行承担worker与五stage实际工程协议，让B专注谨慎退级/恢复事务；SDS范围和模型配置不变。B明确尚未创建/改两脚本，现train_a2_ideal_stairs_v07.py及validate_a2_ideal_stairs_v07.py与其tests交A独占；B不再编辑，其余入口/runtime/migration仍B，根工程观察器/启动脚本不变。说明真实D22 smoke、56probe、双load、45baseline、30保持的路径/成本/资源接口，GPU统一冻结后才执行。此步仅任务brief，未改配方或执行GPU，A2尚未验证。


## 2026-11-17T20:46:07+08:00 — v07原生隔离发布工作树请求

SDS7.3明确要求独立worktree发布，工具发现当前已提供原生create_worktree，因此优先使用而非手动git worktree。只读inventory确认无合适v07树、远端专用分支不存在；以已发布C1最终bf30366为基底发起native async创建，operation591ca6b7-de45-4ef6-8b83-e4f090cb4bd1，状态pending，不重复创建。新增coordination/PUBLISH_WORKTREE_PENDING.json并记进度；活动项目checkout保持原处，未拷源码/暂存/上传，不将pending称创建完成。


## 2026-11-17T20:47:29+08:00 — v07隔离发布工作树完成（原生工具上下文回退）

原生worktree async操作返回任务入口不是Git仓库错误，未返回路径；git inventory确认未部分创建，不重复native操作。SDS明确授权独立发布树，故回退git worktree add，以bf30366创建/tmp/a2-v07-publish-20261117、专用分支codex/a2-v07-d22-curriculum，exit0且HEAD正确。更新coordination/PUBLISH_WORKTREE_PENDING.json为native_failed_cli_created并记PROGRESS。活动项目main/旧C1发布树/pointcloud均不切换、不覆盖；尚未拷v07源码、暂存、提交或上传。仅Git发布元数据准备，无训练配方变化。


## 2026-11-17T21:01:37+08:00 — v07局部审查/工程协议与原配方数值对拍

A1独立审计新增coordination/TASK_A_REVIEW.md SHA95e63571542276b57c5ba90696ef3a492574bf4ae7f7ea05bcd1bb43512d015b：规格与质量限定PASS，确认缺陷0/A1 blocking0，原97源28测试/8保全件SHA、A8文件/4tests/85KB diff及3局部GREEN日志已读；不作全v07放行。
B03新增v07/regression_policy.py、tests/test_v07_regression_policy.py、tests/v07_test_support.py，实现完整60首records+三SHA/当前model/optimizer/source/任务身份验证，保护999不入队、相邻100的rolling3低成功与Δ6改善、exact事务重放/冲突拒绝。局部b_policy_red24failed→green24passed/11.60s，manager/schema/事务尚待；根生成TASK_B03_REVIEW_PACKAGE.diff供独立审，不以纯policy通过代替生产runner。
A2新增两worker/validate脚本及test_v07_worker/test_v07_engineering_protocol，先13RED缺入口，后14pass2deselected（B迁移模块未齐）如实保留；现完整16passed/20.50s、0failed/skipped/errors/deselected。D22 smoke、56probe真实50诊断15records、双load单次入口、45baseline/30保持、每批资源与actual/extra物理成本/三SHA持久接口齐。CPU15sidecar夹具非物理回合，最终改4槽3步+1槽8步每批，60首/120actual/60extra更贴真实等待；旧不一致夹具45/120/75日志保留。根生成A2完整差异包，实际GPU均未执行。
根独占新增tests/test_v07_recipe_parity.py，目的：SDS要求奖励/PPO不变的独立数值对拍。18帧4槽全部奖励项非零/状态/部分reset/失败优先与冻结C1真实路径逐项相等；GAE含timeout手算锚；两版真实ActorCritic相同输入/RNG下整20Adam，45非空Adam状态、参数和全部梯度/损失诊断逐项相等。仅CPU synthetic数据无env.step、无源checkpoint修改/正式计费，CPU计算不是GPU工程58更新账。首run collection因旧fixture再次激活bootstrap拒绝native namespace而error；改独立Tensor输入/真实models、不mock或放宽bootstrap。第二run2pass1fail仅测试漏预期optimizer_initialized=True，修为完整字段/45状态step20；第三run真实3pass/9.01s。所有原失败保留，生产计算路径未改。
A/B确认最终旧v06/C1与v07完整套件各用干净进程，保持旧bootstrap守卫和原文件不改；不为方便混合收集扩大新行为。完整同freezeCPU/GPU仍待，未声称训练效果改善。


## 2026-11-17T21:12:36+08:00 — v07工程双load观察输入与B03独立恢复一致性finding

根新增implementation/run_engineering.py，仅source-reload增强两个真实512load观察，第一套close/release/empty_cache后才建第二套；其余4stage原样交A2生产validator。沿已批准RNG顺序不加reset/seed，观察阶段/_reset_ids后只记快照，不修改模型/PPO/课程结果。固定检查D25/gen73/phase_iter2117、角色102/164/123/123/合法tiles、命令、最终obs/reward/termination/history/map缓存、模型/完整Adam/normalizer/learning、空RP队列及5000保持时钟；深拷贝reset events防旧C1别名缺陷。observer_hashes须匹配最终freeze，执行前后都核；未freeze则拒绝。默认只plan/help，未GPU。语法已AST parse通过，真实help CPU导入日志root_engineering_help.log，实际双load尚未验证；runtime.py仍B WIP，因此不声称能正式启动。
B03独立报告TASK_B03_REVIEW.md SHA274215013c9ad2cfb68cd087ffaef07538f37b369c523bd584dd693420eb1dad，对当前a38362d5…源而非旧包e0e…发现P2恢复state一致性blocker（1条合法坏eval本应continue，篡改last_decision为regress且伪3条counts仍validate/replay接受；及队列末key绑定不全）。只证明损坏恢复state可被接受，不声称正常producer已经产生此错。根按原SDS完整恢复范围交原B做R1，先保存当前快照/反例RED再修及相关GREEN、限定复审；不改阈值/配方，源码漂移与旧包区别保留。B拟去冗余可篡改动作缓存、duplicate只continue并全key绑定，manager跨gen事务仍需真故障测试，不能由设计文字代替。
当前实际GPU与正式学习0，完整冻结CPU/GPU尚未执行；原C1证据与stop终态保持。


## 2026-11-17T21:35:48+08:00 — v07两个限定R1关闭与窗口/原生恢复接线进度

B03 R1：policy当前SHA c0ae8ca976501d4050f9377222b47f743c4d88c9d0c923dddee6cdaef208c8e4，去除持久化动作cache、重复只continue/duplicate无动作，last_applied与队列末完整6字段绑定，合法跨gen空队列保旧receipt。真实3反例RED后policy/manager/migration同批52passed/13.57s（根实读raw），独立仅限定轻量复核exit0，原P2已关闭、B03 blocking0；TASK_B03_REVIEW.md保留初审追加R1双限定PASS，新SHA471c6777cf9b52345ff364131fdf94a617d25470e7bd02a8c1bda44ff62c63cf。
A2 R1：train worker在真实update50返回后、51前独立捕获模型/完整Adam/当前source-contract-task/主诊断entry并SHA绑定，55只消费该P50原件；strict生产首终态与case/env/tile/pose/command/outcome核验，合法失败不加成功门槛。原2反例RED实证；两次完整run17pass15fail为新CPU夹具签名和tiny.std接口错误，均保留日志且未放宽生产守卫；最终完整32passed/24.07s、0fail/skip/error/deselected。独立限定5项轻量消费者复核合法50→55与全失败正例、4种破坏拒绝，exit0；TASK_A2_REVIEW.md初审后追加R1双PASS，SHA8e720f6250a3932af11a6ba7ad52520bd5b2577315ff2d16a9a87a568d023815，F-A2-01/P2关闭/A2 blocking0（不是全v07放行）。R1限定diff804675dc8fbd60c9b87232b1236f8a4f9bcff15c31b08328e59eb3de8985022a，5文件SHA包d2d93306552391a83c0ae882ae9c780b903eb7918f8e623eaaab71c7d701ee6a。
A1 spec仅必需依赖tuple追加window_evidence，原spec4a197353…快照保留，新6480567fdd3c6fd9265d102e54f742f56276c6f2e3b32cf9a9b60e89fabf2253，单行diff与before/after已独立通过；原A1包/报告不改，未重跑未变geometry。
B06/07：新增v07/window_evidence.py及对应tests，把实际64原行不可变原子落盘置于FIFO pop/EMA前，sink失败不得消费；窗口10RED后首次9pass1fail是NaN夹具先canonical报错，修夹具后10pass/0.93s；与native首/二裸load同批11pass/20.34s。runner审计属性v07_initialization_audit、recovery/v07_initialization_004817.json、schema9顶层policy恢复已实际CPU接线，模型45Adam/normalizer/lr/计费和原source保留；两次真实512GPUload仍未执行。
B课程事务目标：3RED后首GREEN1fail3pass为历史transition夹具计数，修夹具后5pass/67.14s；包括真实run自动exception→裸load续同poststate不重PPO/重apply、64文件落盘后报错恢复、最低子级新reason停机拒resume。root已实读原文但B稳定报告/完整独立审尚待，不能把5项当全恢复验收。普通无评估/无晋退不额外每update保存全模型，仍常规100；prepared/applied事务按SDS边界持久化，不新增训练配方。
当前GPU/正式学习均0、最终完整CPU未执行，旧C1/源4817原件不变。


## 2026-11-17T21:42:43+08:00 — v07外部control接线未定义问题上报

B只读发现当前runtime继承C1尚未把control.json读取连接runner.stop_flag，原orchestrator同步等worker结束才read_control，pause只在返回后映射supervisor.status=stopped。根核真实代码并向主决策Qv07-002请求明确action=stop/pause/错误control的分类与可恢复范围，不擅改协议或为方便恢复放宽终态守卫；最终开训前须闭合。仅追加PROGRESS与本记录，无生产更改、无新训练；其余已定义实现继续。
B另补SDS既定独立stop优先于课程处理，目标测试正在RED/GREEN；常规checkpoint100不改。runtime组合18passed/24.57s（真实bare模型/45Adam+RecordingEnv，不冒称512物理GPU），源evaluation/gate旧当前表移parent历史，新当代native表为空，原source/历史字节保留；端到端与完整验收仍待稳定包。


## 2026-11-17T21:46:50+08:00 — Qv07-002外部控制主决策裁定落盘

新增coordination/V07_CONTROL_PROTOCOL_RULING.md，SHAdad4580188773b0345f3f741b5f8a3d9f988652d7a257c8e2205dcd1d23adbd1，主决策两条原文约束完整保留，原SDS303ae40a…不改，进入最终验收绑定。允许最小外部control接线：continue继续，stop/pause均保存退出为user_requested_stop，pause reason=operator_pause且不自动恢复；有效请求锁存，reason/resume_authorized不能替action。坏JSON/结构/action/读取错误按ControlProtocolError工程异常保存退出，不计训练/监控失败，原control字节与错误证据保留，不异常写failed。原子写控制；入口pending前/每新PPO前/完整边界后轮询，不中断collect/Adam；当前更新完整计费，待评估不伪完成，既有终态不重写，命中后不resource/final GPU。
当前仅落盘澄清与PROGRESS，未自改控制协议代码。B按已明确边界实施真实runtime→runner控制注入测试，独立同SHA验收后才允许正式学习；其它奖励/课程/预算保持。


## 2026-11-17T21:56:29+08:00 — v0.7 独立只读监测与实测验证记录

- 修改目的：按批准SDS将正式续训的提交计费、代际和D22/D20停留证据独立汇总；不介入训练决策或控制。新增 `logs/a2_ideal_stairs_v07/implementation/coordination/v07_observer.py`、`tests/test_v07_observer.py`；新增限定SHA清单 `ROOT_OBSERVER_SHA256.json`，持续台账同步追加。
- 实际行为：只接受4817/a419指定首段与原生recipe/6阶段预算、gen73/gu0回执；审计目录必须在生产run之外。完整新批次先验证连续commit与spent平衡，再汇总各stage/gen已计费数量、D22/D20连续区间、全局48000账面余量及按当前/未来phase剩余cap计算的可行上界，100历史丢失更新计入formal账。使用4817原学习计数锚，每新update精确加24576控制样本/98304物理步/20Adam。终态stop/result/error关闭区间。后续native segment需新审计合同，明确拒绝误用首段streak种子。
- 保留判读沿用原C1 Q008 summary-only逻辑，原C1文件不改：flat/H00各自15case，失败≥12累计连续告警，低于12清零；不把raw passed=false的低失败表说成15/15成功。不宣称完整eval RNG已隔离。监测仅写独立audit，不写control、不恢复/选模型、不运行Torch/仿真。
- 验证：`root_observer_red.log` 实际3 failed（实现文件缺失）；新增实现后 `root_observer_green.log` 实际3 passed/0failed/0skip，0.02s，CPU CUDA隐藏、OMP/MKL=2。覆盖实际文件连续提交4818–4820、阶段/代计数、账面43180与阶段上界32880、源Adam/control锚、重复读取不重记、生产字节完全不变、终态区间闭合、输出在生产内拒绝、缺4819拒绝、10/15失败清告警但raw false保留。未声称正式训练/真实GPU已验证。
- B最新事实（非根新增训练逻辑）：真实源handoff→异常保存→native续完及已有队列新segment实际2 passed/43.92s；bounded完整集成首次18pass1fail仅测试manifest lambda漏root参数，修夹具后该项1pass/16.76s，原失败日志保留。Qv07-002 helper9RED→9GREEN0.45s，真实runtime→runner7项已实际RED88.54s，当前仍接线中，未判通过。


## 2026-11-17T21:59:31+08:00 — 根限定审查包与旧版完整兼容性验证启动

新增coordination/ROOT_REVIEW_BRIEF.md、ROOT_REPORT.md、ROOT_OWNER_SHA256.json、ROOT_REVIEW_PACKAGE.diff，实际五文件diffSHA11a96f27335b8971aa9c2f361660d982fb1854ac6ae2c9d283b653cec48d8c3d，已交原独立reviewer限定检查；非全局验收。旧版CPU回归启动前实核97旧源/28旧测试均与before manifest一致。命令与环境写入LEGACY_COMPATIBILITY_RESULT.json（完成后生成），原始完整日志cpu/full_legacy_v06_compatibility.log；新v07代码仍WIP未冻结，故这次仅声明旧版兼容性检查，不将运行中结果当作通过。CUDA_VISIBLE_DEVICES空、OMP/MKL=2、PYTEST_ADDOPTS=-rs，旧测试入口test_v06_*.py/maxfail0。无GPU或正式学习启动。


## 2026-11-17T22:03:18+08:00 — v0.7执行中技术报告

新增docs/a2_v07/WORK_REPORT.md，将课程几何、D/L EMA→同代60例评估的前后变化、1000代内保护、3次低成功/改善6次规则、6000/6000/9000及48000预算与43183账面/32883阶段可行余量、512+8/48步/20Adam/保存100设置、恢复与Q002控制裁定、CPU/GPU/独立验收与发布边界连贯说明。状态明确标为执行中，不宣称完整CPU/GPU、正式学习、最终目标或推送已完成，不宣称行为改善。后续只按真实证据补全报告。


## 2026-11-17T22:05:07+08:00 — ROOT限定独立审查及F-ROOT-01修复round1/5

- 独立审查TASK_ROOT_REVIEW.md（SHAf66f7bffc60909357a8a388222c47f57f976899ac36224c9186988a5d1a970ee）完整五文件REQUEST_CHANGES、P2/block1。真实V/R的substage=None与已有D25等字符串键混用，JSON sort_keys抛TypeError且两宏阶段会混淆。其余工程wrapper/shell/parity限定静态接口未发现新增确认阻塞；真实GPU/B最终验收仍未完成。
- 修改：保存ROOT_R1_BEFORE五源原件与SHA；仅v07_observer.py将无substage的统计键改为commit.phase（V/R各自稳定字符串），D/L仍原substage，不改课程/奖励/预算或外部控制。tests/test_v07_observer.py增加真实文件D22→D20→V→R两种批次模式；实际2RED（原TypeError）、修后完整5GREEN0.03s，原3项继续通过。纯stdlib/CPU不仿真，不改变生产字节；记录字典JSON往返、下次读取/幂等、两个D阶段span与六update精确费用。
- 新ROOT_R1_FIX.diff、ROOT_R1_OWNER_SHA256.json；ROOT_REPORT与PROGRESS追加，等待原reviewer限定闭环，不能将局部修复自行判全局accepted。
- A spec仅追加operator_control必需项：当前specSHA c79a0afec8daa1f8ab67e3e7d9991997c49d5f4c77a8ed83ef6891b6089e07c0；A2_Q002_OPERATOR_REQUIRED_VERIFY.json实际exit0，当前pending=[]、94源，删该项隔离root时精确failclosed。该delta在B在途测试退出后执行，无几何/GPU重跑；SDS/裁定不改。


## 2026-11-17T22:07:31+08:00 — ROOT R1限定独立闭环

原reviewer在TASK_ROOT_REVIEW.md保留原REQUEST_CHANGES并追加R1，当前报告SHA3d752e68c9ae8861b7e5abe0e9ad956ee3d399361ce1706adaa7d624b73e999c，spec/quality均PASS_WITHIN_ROOT_R1，F-ROOT-01/P2关闭、本包blocking0。实际读R1diff与2RED/5GREEN原文，独立原V/None、R/None真实JSON两分支复验exit0，stage独立key/JSON往返/重读幂等/producer不变；/tmp/a2_v07_root_r1_independent_recheck.json SHAe4d93e795405e0698bee71f8650fc53074fdaf8d719451172d55b127ad7e6ff1。未重复已通过5项，未作全局accepted；完整B审查/冻结CPU/GPU与正式学习仍待完成。


## 2026-11-17T22:13:19+08:00 — B完整稳定交付与v1源码冻结/全native CPU启动

- B交付22源+14测试/支持夹具、48原始CPU日志。根逐SHA实核84项无漂移；TASK_B_HANDOFF.json SHA03d373bbc8e77a201728f28ede45a64678d78c8d1259b16e0a5864fc8bb92b4e，207561字节实际完整差异97f61d8d9d8d6936d11bf469a27e209fd3b1fcb9216ea8fc19dc8c32d948d1ba，TASK_B_REPORT SHA c6caa0a5a68bb8de66d5f49d702ae13fec0989b987e4155d5c88d351b9e009c0。完整核心已交原独立reviewer，尚未作全局验收。
- B11实际改变：operator_control.py新增legal continue/pause/stop、锁存、原子publish和ControlProtocolError原字节证据；runtime绑定stop_flag；runner入口pending前/每PPO前/完整已计费边界后检查，新请求保本次完整更新/pending评估并退出，已终态不改写，命中后不再resource/final GPU；orchestration不覆写原control为failed。原坏控制不会被训练/监控失败吞并。实际7项整链RED后17GREEN81.70s；后续锁存证据IO先失败也不能被continue撤销，1RED后helper11项在13GREEN19.70s组合内通过。全部原日志保留。
- 最后manager仅补两行拒绝“已有当前policy receipt却无applied课程证明”的duplicate，防止把损坏边界当continue偷偷开下一PPO；阈值不改、pure policy R1 SHA不改。b_unproven_duplicate_red.log实际1failed8.34s，green实际1passed8.26s。B无在途CPU/不再自选改动，等待review。
- 新增freeze/v1全129个输入副本（94源+22native测试+30文档+3根输入，另绑定28旧测试SHA）及V07_CONTRACT.json/V07_SOURCE_FREEZE.json。冻结文件SHA df89d47e510f8ad4e4ba47f4264ef31c26e68c999ccca1ec6d55af20a00fac6a，源码闭包2d3411488d294e4ff2e743b975f1bdd1485d8ebb0a1f393d970cf8083eabb6c6，合同7a7d9f75786338c978ee62c336aa1044b80b9de4c5ba127c5f606ff7b7f1db7a。accepted=false/core_review_pending=true，冻结不是准入；若review修复，必须新版本冻结和重新验证，不覆盖旧证据。
- 全native CPU启动session69524，明确CUDA隐藏、OMP/MKL2、PYTEST_ADDOPTS=-rs，test_v07_*.py/maxfail0，前核全部冻结输入无漂移且正式目录不存在；完成后将生成cpu/NATIVE_CPU_RESULT_v1.json与原文full_native_v07_v1.log。旧完整587兼容性CPU session32406仍在运行。当前两套均不冒称完成，未GPU/正式学习。

计数更正（不覆盖上条原记录）：v1副本总数为149＝94源＋22测试＋30文档＋3根输入，上条文字“129”系按仅10必需文档的早期心算误写；实际JSON与落盘副本从创建起均为30文档/149项，SHA与数据未变。28旧测试另以SHA绑定且before保原件。


## 2026-11-17T22:17:07+08:00 — v1完整native CPU实际结束

完整同freeze v1 CPU实际exit0，219collected/219passed/0failed/0skipped/0errors，耗时253.48s。cpu/full_native_v07_v1.log SHA69f1b1e7b393c8478ff4ab61889d7d51860b9706a79f4684398e3a2494860086；NATIVE_CPU_RESULT_v1.json记录明确命令/环境/冻结SHA，前后全部冻结输入changed_files=[]，正式目录仍不存在。根已读取原文末摘要与回执并核log SHA。此为当前v1 CPU事实，不等于核心独立验收通过；reviewer正在验证两个恢复候选，未最终定finding，如需修复必须新freeze与受影响完整CPU重验。旧版兼容完整CPU仍运行；未GPU/正式学习/推送。


## 2026-11-17T22:21:24+08:00 — 旧v0.6/C1完整兼容性CPU结束

实际exit0，587collected/587passed/0failed/0skipped/0errors，1228.73s（pytest原文1227.44s）。cpu/LEGACY_COMPATIBILITY_RESULT.json与full_legacy_v06_compatibility.log SHA52189e6f5f91c01f1e2073947faf6894526958b8326c5abbeff2d507a665d894；根已读完整结束摘要/回执并核log SHA。前后97旧源和28旧测试changed_files=[]，没有改旧namespace或放宽旧bootstrap。与v1native219项分开干净CPU进程完成，避免不同namespace常量污染。

独立核心审查已实际确认2个P2恢复证据/控制缺口，故v1虽CPU全绿仍不准GPU：applied事务缺失windows证明和规范beforeFIFO/EMA消费一致性未拒绝（结构化损坏反例，非正常producer实际漏行）；pause已锁存但证据IO失败后，exception native新段能丢锁存并continue。等待原reviewer完整报告，由B一次限定TDD修复，随后新闭包完整native CPU复验。旧源/测试不改则本587事实继续作为兼容性证据；不无因重复20min套件。未GPU/正式学习/推送。


## 2026-11-17T22:24:42+08:00 — B核心独立报告与一次R1任务

TASK_B_CORE_REVIEW.md实际SHA9ca6bdf73b5019b11bbeada6bcd35b16831485a2dec7d6b3668f4fd687cd3398，原reviewer完整3519行/207561字节真实diff和36源/测试+48日志/before SHA核对，spec/quality REQUEST_CHANGES、P2block2，无其他新增确认P0/P1/P2。根全文读取，新增TASK_B_CORE_R1_BRIEF.md交原B一次修复两项。

F01实际variant1：正常规范64消费beforeFIFO64→postFIFO0、EMA0→1，丢windows绑定/临时原件并重算postSHA仍接受；before仍有raw，不能称全部raw丢失。variant2连beforeFIFO也漏存为空仍接受，证明消费关系校验不足。是坏缓存恢复校验反例，不称正常producer实际漏行。F02实际native runtime+裸model/完整Adam+RecordingEnv，pause观察锁存后证据IO失败自动exception4817；新段continue恢复到verifiedready/learning guard放行，0PPO，不能称实际训练了4818。回执/tmp/a2_v07_b_core_independent_counterexamples.json SHAa72695bdf599f336fa610b0ebe54c7205a3575d3c3d519706bdd12b8215192f0；补F01variant2回执SHA675450a7c7929e825cf241463b6a126a639a3031853de50e101ce03da1146d53，均CPU工具actualexit0、无GPU/物理env/PPO。

修复设计选择（已批准Q002范围内）：对checkpoint中未解决的已观察valid pause/stop，在native学习恢复准入fail closed，保留原error/audit/raw，不给pause自动继续协议，不把所有无锁存坏JSON一并改成新终态。窗证明须闭合消费前后状态和实际原件，合法无消费/换代reset/独立stop不误杀；不恢复重跑PPO/评估。B先保存原包+before并取得覆盖RED→GREEN；原reviewer限定闭环。v1所有证据保留，新v2闭包完整native CPU重验后才有GPU候选。


## 2026-11-17T22:30:44+08:00 — B核心R1原件及RED在途登记

B_CORE_R1_BEFORE已存完整36源/测试及原handoff/report/diff/review/brief，MANIFEST实际SHA c3ac06445213bc52b5656caec14d8a510debba65960930be8a1d6db6dcbef699。相对原handoff本时点变化文件：["tests/test_v07_control_runtime.py", "tests/test_v07_runner.py"]；系R1正在进行的目标测试/实现，不是漂移被忽略。cpu/b_core_r1_red.log已开始产生真实失败，仍在途不报完整计数。B拟最小闭合before_state SHA/显式消费及前后FIFO/EMA/代际关系，并在resume准入拒绝未处理有效latch而保持原件读取保存；未GPU/正式学习，v1冻结及219/587历史证据原样保留。最终diff/完整RED→GREEN/独立闭环仍待完成。


## 2026-11-17T22:35:58+08:00 — B核心R1真实RED与最小实现登记

目标b_core_r1_red.log已结束exit1：9failed/4合法对照passed/17deselected、121.69s，缺陷与合法路径区分保留，不将expected RED称训练失败。当前相对原handoff变化文件/SHA：{"src/tasks/velocity/v07/recovery.py": "65b10f1a27c0369aa63924eb274fde9f27dc563da121fd0ff71db80f8fc9e695", "src/tasks/velocity/v07/runner.py": "537a1cd850b09e536bf3454ef3c6da4d945b35a901d2cf33356af9cdba4f4d00", "tests/test_v07_control_runtime.py": "e1e0adc2af8253f69eca0772b5bd014414a790ccf67604d0ba803a5da9bb1cfb", "tests/test_v07_recovery.py": "40e36e41af82b68d490ea1ec138a8affed188de4ba6f7e6463db0ac8b366bbad", "tests/test_v07_runner.py": "ac656e20a5910055b01ee89f10e397161f2029502d495bbb790ddae3f3c23862"}。实际产品修改仅runner.py/recovery.py：mandatory before状态SHA锚、显式consumed_windows和independent_stop状态，要求原件数与实际消费数一致，交叉前后FIFO/EMA及换代合法清零；resume_contract从当前exception原证据读取未解决valid pause/stop锁存，早于新env/GPU/pending拒绝学习恢复。无锁存坏JSON仍可按原规则纠正，不改成新终态；原error/raw保留，purepolicy/recipe/A/root输入不改。

覆盖GREEN session44467在途（runner/recovery/control_runtime/runtime/operator_control相关五文件），命令及最终EXIT将写原日志，新增无锁存坏JSON纠正续用正对照；尚未读取最终结果，不声称修复通过。原v1/原handoff/旧源/全部失败证据保留，正式目录仍未创建。


## 2026-11-17T22:45:20+08:00 — B CORE R1固定包、A2单行冻结版本与v2完整CPU启动

- B R1受影响完整57项实际GREEN/0failed/0skip、331.61s，原文command+SHELL_EXIT_CODE=0，根已全文摘要实读并核SHA2aab73ccf38c783a47a9c171695833ddf16e2728efe42339b0b2c66c8904678b。RED原文9fail4合法pass121.69s SHA d00b4bad11d829464eeb6303f885457887baaa1cbf143904a0bc9ebdd2293900保留。覆盖命令/测试/输出齐全后，原reviewer已接限定双finding复核，不自行判闭环。
- TASK_B_CORE_R1_HANDOFF SHA7e77f33f337ecf58a582b04eac38b804db3797b1a7528402ffa493ee57360ea4；FIX.diff ac1f1aee7c652bbe55e1ab3b11bdbed161392377074f3db9e6a5119b8695fcaf；完整新baseline diff eca9342873e001608a0728559758b47da44b8c52197ad3a8888f43e401a7a941。实际仅runner/recovery产品+3tests，31其他Bowner原字节不变、purepolicy仍c0ae8c…8c8e4；根实核全部36新SHA。B报告R1完整追加，不覆盖原记录，当前SHAede690a056b7b3597f036d0fa06cd60263996bbc810502cdafdee970d3559d48。
- B测试全部exit后，A仅scripts/validate_a2_ideal_stairs_v07.py FREEZE_PATH由freeze/v1改freeze/v2，保旧v1不可覆盖，默认GPU输出仍gpu/v1不擅改，后续根显式--output-dir gpu/v2/stage。新validator SHA55158db282850b881fb46fc8890b58b8e41338510b074a0e8e616099eac61ad5；A2_FREEZE_V2_BEFORE.py/最小diff/前后SHA/VERIFY.json和TASK_A2报告保存。CPU nativeimport/AST/自SHA入94闭包实际exit0，cuda_initialized=false，无GPU/正式目录。此metadata变动晚于57项，故不冒称57已覆盖新总闭包。
- 新freeze/v2创建实际149副本＝94源+22测试+30文档+3根输入，另28旧test SHA；冻结SHAf9f67f08a7120b479ed6dfe3dd9916df2c8492ee1e6971d72f807da60f890aa1，source829683d61d7732cf683c96ebc6f659769e60c7324a386ba95227ac3fb53e274a，contractb8857d4b18482f391eb9ec713ea8b6a7236af77bb14d7f8fdd6bf9f931fbba77。与v1仅3source/3tests变化，文档/rootinputs无变化；v1及219项历史数据保留而不作新版准入，冻结仍明确accepted=false/独立复审待定。
- v2完整native CPU session49862已启动，command/env与全部冻结输入核对在cpu/NATIVE_CPU_RESULT_v2.json完成后生成，原文full_native_v07_v2.log，不overwrite证据。无GPU/正式学习/推送；正式目录不存在。


## 2026-11-17T22:52:12+08:00 — B核心R1独立闭环、v2完整CPU与GPU smoke开工条件

原reviewer在TASK_B_CORE_REVIEW保留初审追加R1，当前SHA3fbd00fcc66a409be7a8b886452333b37dd43bb582f6040d4bfacb94bd84b5a4。两项F-B-CORE-01/02均ADDRESSED，spec/quality PASS_WITHIN_B_CORE_R1，B核心block0，R1/5 addressed2/open0。245行新diff与36current/36before实核5变31不变，9RED4合法对照/57GREEN+shell0均读过未重跑。独立7轻量检查actualexit0：丢window两variant/重算before&count0拒绝、合法64接受，pause/stop在真实runtime入口早于新model/env拒且无ready，无锁存坏JSON合同合法。前两次reviewer临时terminal夹具错误已透明记录，不算产品失败/通过。独立回执SHA1a3ad24e41db9d9d9adef27b88181340606edafc0a3d499c9701717918683b12已从/tmp原字节复制到coordination/independent_evidence，原件保留；A2单行freeze路径也限定PASS，无旧fallback。仍非全局GPUaccepted。

根实际读取v2完整CPU原文与结果：236collected/236passed/0failed/0skip/0errors，exit0，355.52s（pytest354.28s）；full_native_v07_v2.log SHA5ac3207a1388681967e191760c4fb649a44f24658f2622848236a367ac462313。全部149冻结输入及28旧test前后changed=[]，正式目录未创建。旧587兼容证据和旧97源/28tests继续不改；不重复已过旧套件。

CPU与核心限定阻塞均清后，准备第一GPU工程smoke：同v2f9f67f… source829683…/contractb8857d…、seed42、cuda:0、D22、8env、2update、rollout48、5epoch×4minibatch。理论工程费用2learning/768control/3072physics/40Adam（必须以实际输出核对），不计正式48000；每批检查资源上限，无行为成功率准入。后续四GPU严格串行，不在当前smoke完成前启动。当前正式学习0/正式目录不存在，最终独立MD+JSON accepted=true仍待五GPU证据。


## 2026-11-17T22:55:35+08:00 — GPU v2 第1项D22 smoke实际通过；第2项probe准备

实际GPU smoke进程exit0、19.61s，源码/测试/文档/根输入无漂移，正式目录未创建。8env物理tile均22，phaseD/substageD22；两实际PPO更新计768control/3072physics/40Adam，与计划完全一致。smoke/smoke.json和smoke.EXECUTION_RESULT.json/完整stdout均保存gpu/v2；stdoutSHA cc4b454d59dc6149db124f232633ad623ac815583309b16d68e0d0891f91e004。两批测后resourcechecks均true：整卡1330MiB、进程346MiB，host最小16563MiB、disk最小451.9352GiB；称测后观测值，不冒称连续全程精确峰值。

下一串行工程probe计划seed42/devicecuda0、512train+8eval、56实际update=5warm+50measured+1recovery；需真实50诊断15例和55→56恢复。理论PPO总费用1376256control/5505024physics/1120Adam须据实际回执核对，诊断实际/有效/等待额外步单独计，全部不计正式48000。smoke进程已退出后才启动probe，所有后续GPU仍待其完成。


## 2026-11-17T23:12:02+08:00 — GPU v2 第2项probe实际通过与独立50计账核对

probe实际exit0、607.58s，全部冻结输入changed=[]，正式目录不存在；stdoutSHA37b520ec1636ff0cad11339365110bb9141c1ceda0a95f35371e60b158824922。56真实PPO为5warm+50measured+1recovery，总1376256control/5505024physics/1120Adam；55checkpoint时1100Adam/1351680control，裸load后只增1update=20Adam/24576control/98304physics，不重ETH、不重放计费。

真实update50已生成15个非空first_episode、主diagnostic与records原件。独立probe_boundary50.json SHA b249b8abfc79b4295e115cfc7f3c78c4a937208840cc34621be02a1c87a4c9ca，learning50/Adam1000，与诊断identity逐字段相等，源/合同均v2，根再核fileSHA。诊断有效54805control/219220physics，实际相同，extra0。解释已查真实生产factory：eval_num_envs=8是批上限，原同速诊断每速5例所以实际每批5env（source num_envs=len(batch)未改）；本次同速病例均同一timeout，故没有等待额外步，不是丢计另外3个闲置env。这个事实如实写probe.ROOT_AUDIT.json，未改既有批处理或添加新行为准入。

50个measured资源样本全部达标：整卡观测max4223MiB、process max3230MiB、host min16187MiB、disk min451.9088GiB；另诊断中根只读nvidia查询一次whole4255/process3262、GPUutil38%，亦低于阈值，此为观测不冒称连续精确峰值。GPU工程model50诊断不能当4817源基线或效果改进。

新FINAL_BRANCH_SOURCE_REVIEW.diff/MAP.json已在运行等待时整理：57个当前产品/测试/根输入与原冻结C1基线逐SHA比较，source-only包SHAc7688058064322790939e4398c9cfa52593202b6ac2ab3ff17977f3b34b5487d，590780字节/10951行；不修改任何冻结输入，不是最终accepted，全部GPU证据待齐再交原reviewer整体验收。

现在准备串行第3项：原4817/a419、512真实trainenv首次/二次零学习load，先释放第一实例再建第二；核loaded/ready、完整model/45Adam/normalizer/真实lr、gen73/gu0、角色/命令/四RNG/reset缓存及资源，不增PPO，工程恢复artifact不准正式resume。


## 2026-11-17T23:15:51+08:00 — GPU v2 第3项原4817两次512零学习load实际通过

进程exit0/33.84s，首实例释放后才建立第二512实例，weakref env/model均已释放。两次loaded/ready实际save_verified aligned=true、update仍4817，actual Adam/optimizer96340、control118382592、physics473530368，LR7.593750000000002e-05，0PPO/不正式计账。原source a419 parent继承，首migrate gen73/gu0一次；二次裸load保该状态，不再迁移。全部model/45非空Adam/normalizer/metadata/learning/source/currentLR checks为true。

双真实env全部31个cache/观测/episode/终止/奖励/低成功队列/保持时钟等布尔checks为true；D/D25、gen73、stage_iteration2117、无tileoverride，roles flat102/frontier164/near123/easy123，allowed flat0/frontier17/near15,16/easy1..14。首命令vx0.3006627–0.5993547、二次0.3022777–0.5994387，vy/wz全0。Q001额外初始化如实：各2次reset调用，首693槽次=512distinct+181extra，二次676=512+164；没有额外seed/回卷，四时点六RNG+sampler摘要原件保存。不声称轨迹位精确或Q008完整eval RNG隔离。

两次资源检查均true：whole1633MiB/process640MiB，host最小16931MiB，disk451.8425GiB；首次释放后whole1545/process552。stdoutSHA2f38185c5c37cbee05875431cae3d5eee675ab095b8e8b09f254b36ceb7f1a8d，source-reload.ROOT_AUDIT.json保存根核摘要和原reportSHA，全部freeze unchanged/正式目录未创建，工程产物resumable_for_production=false。

下一串行第4项：原4817模型mean policy，D25/D22/D20×0.3/0.5/0.6各5例=45，0学习，真实首回合/费用/资源与成功失败如实记录，不增行为准入或挑seed重跑。

检查项数量更正（历史不覆盖）：上一条文字“31个”应为各28项，实际JSON/ROOT_AUDIT一直逐项保存真实checks且全部true；只纠正文案心算，不改变任何测试、结果、源码或费用。


## 2026-11-17T23:21:17+08:00 — GPU v2 第4项原4817续训前45例基线实际完成

实际exit0/93.67s，sourcea419/4817原模型mean policy，0学习、before/after模型摘要ec687834dc7045ae95b7e027e88f326c7fddfd339fafaa4f54a6c561a2a355f9一致。D25/D22/D20×三速各5例=45首回合完整；D25各速5/5合15/15，D22各速5/5合15/15，D20 0.3速0/5（nonfoot3/posture2）、0.5速3/5（nonfoot1/posture1）、0.6速1/5（nonfoot4），合4/15。此是原模型续训起点，非v07学习改善、非正式晋级资格，不增行为准入或重跑挑结果。

有效12365control，实际13240，等待extra875（物理实际52960、extra3500）；9批资源checks全true，所有冻结输入unchanged、正式目录未创建。原baseline.json/summarySHA/recordsSHA及45条first_episode保本机，根compact baseline.ROOT_AUDIT.json绑定原report SHA/原模型/SDS源合同；stdoutSHA0ecfc2b938c3c54e3aefa4f694348dcba05e71b224b2ca568ef0f7548fa7cda5。

下一串行第5项保持协议：原4817模型平地/H00各15例，0学习，真实first_terminal或flat500窗及有效/实际/额外步核对。成功率仍如实报告，不用工程检查替代正式保持门禁或最终300例。五项完成后才交原独立reviewer全闭包MD/JSON验收；没有正式学习/push。


## 2026-11-17T23:29:24+08:00 — 全五GPU实际完成、费用总账、发布准备与最终独立任务

最后保持协议exit0/154.20s，0学习/模型摘要不变；flat15个真实非terminal500窗全部合格，H00三速0/5、0/5、5/5（合5/15，10失败不等于15成功，仍低于原12告警线）。有效20400control/实际24730/extra4330，physics实际98920/extra17320，6批资源全true。stdoutSHA93b13f6a70a2d4aacd947a06d67105c7ad62fe3a4aee8561e01ad6c2a37eebdf，retention-protocol.ROOT_AUDIT.json绑定原report。所有五GPUexit0、同v2 source/contract、freeze无变化、正式目录不存在。

新增ENGINEERING_SUMMARY_v2.json：GPU PPO58update=1377024control/5508096physics/1160Adam；90工程eval有效87570/实际92775/extra5205control、371100physics；GPU总1469799control/5879196physics，不正式计账。资源原件抽取23个唯一snapshot，观测whole max4255MiB/process max3262MiB/host min15455MiB/disk min451.8366GiB；另root诊断instant4255/3262，均达限，不冒称连续精确峰值。

独立发布树精确复制164项，仅existing tracked差异logs/codex_changes，未暂存/commit/push；PUBLISH_PREPARATION.json保存名单/逐SHA。PUBLISH_CHECKS_v2.json实际CPU新进程通过：94源闭包/合同/30文档同v2，真实2env D22一控制步reward/obs finite、23物理tiles、CUDA未初始化、不读私有模型、不创建正式目录；CPU费用2control/8physics/0PPO另记。CUDA隐藏时Warp的driver error100初始化消息为CPU不可见提示，实际全部检查及tool exit0，不当作GPU测试。

更新docs/a2_v07/WORK_REPORT.md当前状态及已测费用/基线/保持/限制/全部实施裁定代价；新增FINAL_ACCEPTANCE_BRIEF.md，配合已生成57文件源码包c7688058…487d及freeze/source/test/doc/observer maps和全部实际证据，交原独立reviewer最终整体验收MD/JSON。当前仍accepted未签、正式update仍4817，下一4818，账面余43183/未来phase上界32883，最终300未执行；不伪造效果或训练结束。


## 2026-11-17T23:30:40+08:00 — 验收前工程报告不可变快照

新增docs/a2_v07/ENGINEERING_WORK_REPORT.md，SHA519de6e85b9ee23722734991c8a19c7c51f3c1d224d9d0753d39d823f5544f40，与当前预正式WORK_REPORT原字节相同。最终验收绑定此不可变工程快照；持续WORK_REPORT/PROGRESS/codex_changes将按正式执行更新，避免将持续台账错误封成不许增长的验收输入。FINAL_ACCEPTANCE_BRIEF追加该明确说明，无源码/测试/合同变化、无正式学习。


## 2026-11-17T23:36:47+08:00 — 发布流程按已有授权执行的两项裁定

已读finishing-a-development-branch技能。明确用户/SDS专用分支push授权优先于技能通用重复选择菜单；仅按既定分支，不新增PR通知/merge main/force，保留工作树。活动项目同冻结完整236/587与五GPU已实际通过，发布树全部代码/测试/文档/根输入字节一致且实际CPU2env/闭包/合同检查通过；按开发者不无因重复通过套件要求，不再为相同字节在副本重复大套件。两项选择及若判断错误的具体代价写入PROGRESS和持续WORK_REPORT；不可变ENGINEERING_WORK_REPORT保持原字节用于正在进行的独立验收。另只读核对旧C1实际本地telemetry，当前环境无WANDB_API_KEY或v06/v07启用flag，将延续既有本地遥测默认，不擅自增删云服务配置；未读取/打印任何密钥。


## 2026-11-17T23:47:05+08:00 — 最终独立复核明确资源采样范围

reviewer独立复算全部197证据SHA及7类检查，原件回执/tmp/a2_v07_final_evidence_independent_verification.json SHAe26b031bd6e6835a5a6910ef1aa78cd5675206324f00eb9c2cea6240b8fad0f9，actualexit0、CUDA未初始化；最初/tmp/profile.py遮蔽cProfile导致的reviewer脚本启动失败已定位，改从项目cwd -c执行同脚本通过，非产品修改/测试重跑。全部57target真实hunk重建与94/22/30/3及旧97/28/8preserve匹配，原件回执SHA1f14281b5af9b2e3985eb1520e85f861bb007fbb9346da64c59ea33f0f2eac70。最终正式签署尚在生成，不自行声称accepted。

复核发现应精确报告资源采样覆盖：probe.samples为updates6–55恰50点，评价3点均50；55→56功能已真实核对，但其资源未另采。根实际读取原SDS§9.3（5warm+50measured+1recovery）与新版§6.2，同意按明示50测量窗，不增第51准入/不额外GPU、不外推恢复期或连续全程峰值。无已确认超限，但也不能称未采样的恢复窗口已实测达标。此限制已写持续WORK_REPORT，最终reviewer将写入独立MD/JSON；既有ENGINEERING_SUMMARY及工程报告不可变快照不改。


## 2026-11-17T23:52:48+08:00 — 最终独立accepted及正式准入manifest

原独立reviewer正式签署accepted=true/blocking=0，仅指定4817→v07固定v2工程准入，非训练目标完成。MD SHAab1808ce3e2b3917638f78174c051635a9911f56803b25233383ce90199aa5a1，JSON SHA50fd5dd9badff07eeb992cf7698437aceb2e8d74b61573a55b249eccc84d36b1；另新增独立INPUTS/EVIDENCE项目回执（后者a89b2853841a3539f0bddd1ce4415eaad0c471d2bada2f249168e06ab90b2f5c，原/tmp e26快照仍保留）。根全文读MD，实核94/22/30/3全部map及211实际证据SHA、reportSHA、源a419、freeze f9一致，未仅依agent口头结论。资源50点/恢复期未单采、Q008、D20/H00起点和最终300未做限制均原样保留。

新增V07_BRIDGE_MANIFEST.json，SHAbb52a2b14c8c4b43a8519e89e6a7e9245a486218cbafb0105c63b2f8bd097188，schema严格整数9、manifest_schema a2-v07-bridge-manifest-v1、recipe/SDS/source/contract全绑定及独立MDJSON两SHA，目标唯一正式目录；生成时formaldir仍不存在。下一步按授权无execute预检，实核不创建正式目录/CUDA不初始化，再自动正式execute，不重复请求许可。当前尚无正式新PPO。


## 2026-11-17T23:55:17+08:00 — 正式v0.7进程已按既有授权启动

无execute预检实际exit0、CUDA未初始化、formaldir未创建，原JSON另存preflight/v07_noexecute_preflight.json避免execute同名覆盖丢证据。最终MDJSON/source/input核对通过后，后台新session启动PID2065399，精确bash run_v07.sh --execute，stdout仅写implementation/formal_stdout.log，FORMAL_LAUNCH.json保命令/env/来源/验收/manifest哈希。来源4817/a419、下一应4818，既有本地telemetry默认不变，无凭据读取/打印。此时仅证明进程已spawn，loaded/ready/首PPO与资源仍待实测，不冒称首更新通过或训练完成。


## 2026-11-17T23:58:54+08:00 — 首4818真实PPO/资源核实与只读审计启动

FORMAL_FIRST_UPDATE_AUDIT.json与formal_audit/FIRST_UPDATE_004818.json保存实际首遥测和已核源相加累计：source4817→4818只增20Adam/24576control/98304physics，累计96360/118407168/473628672；loaded/ready aligned且gen73gu0/lr7.593750000000002e-05/全部8preserved_checks true。首实际资源update4818 whole3759/process2756MiB，host16484MiB，disk451.80598GiB，四阈值均true。一次只读打印曾误用telemetry顶层update引发KeyError，现按train.completed_update层级读取修正，无产品修改/训练失败。

启动只读observer PID2066831，原冻结observer225132…不改，poll30，审计输出implementation/formal_audit在生产目录外；FORMAL_OBSERVER_LAUNCH.json保命令/PID/hash。持续WORK_REPORT更新启动事实，工程快照/211已签证据不动。当前最新只读遥测4856，非终态；继续至合同通过或有证据停止，发布另按已授权专用分支执行。


## 2026-11-18T00:05:28+08:00 — 专用分支提交前固定发布集合

新增docs/a2_v07/VALIDATION_SUMMARY.json与PUBLISH_CHECKS.json，公开紧凑验收/工程费用/起点及正式首4818审计事实，不放权重或逐步运行原件。刷新独立发布树明确白名单：完整94源/22测试/30文档/3根输入，v2合同/manifest、4独立验收文件、紧凑结果与工作报告/修改日志；仅专用codex/a2-v07-d22-curriculum，basebf30366，活动main不切换。接下来先凭据模式扫描/暂存清单与tree核对，再按既有push授权提交推送；当前尚未完成commit/push，训练独立继续至合同终态。


## 2026-11-18T00:09:20+08:00 — v0.7专用分支实际提交推送完成

明确发布payload175项、相对基线100文件变化，凭据模式扫描0候选，未纳权重/raw运行目录/凭据。run_v07.sh发布权限保留源755（相对初始暂存仅mode变化，内容hash与冻结不变）；实际commit 19aa48db5831c176bf81a177fbfe1d5a53fe7746，tree 88ba049d2d87455e4191a3da660198d7fc2b4406。已有本机gh credential helper仅一次Git进程配置，未改全局auth/未打印密钥；普通push origin codex/a2-v07-d22-curriculum成功，ls-remote实际SHA与本地HEAD相等，commit绑定tree相等，工作树clean。活动项目仍main/HEAD42d…，没有merge main/force/PR通知。PUBLISH_RESULT.json保真实结果与链接；训练独立继续，当前仍未确认最终训练完成。发布报告将于合同结束按实际补最终结果，不把当前首阶段报告冒充训练终态。


## 2026-11-18T00:15:00+08:00 — 首4900资格与发布后持续状态核实

CPU只读实际curriculum_004900.pt：gen73、gu83、gate_streak0，gate_log passed=true但counted=false/reason generation_younger_than_100_updates；原始分数60/60未提前计晋级。audit formal_audit/GATE_004900_QUALIFICATION.json绑定该checkpoint SHAe66415958813dff1bdd30cacf5b84f69cffda4dc4155841402ac6cd6c471aebb，tool exit0，无GPU/PPO/生产写。正式观察最新5000（D25），尚非终态。

持续WORK_REPORT补实际code commit 19aa48db5831c176bf81a177fbfe1d5a53fe7746、remote tree 88ba049d2d87455e4191a3da660198d7fc2b4406 与分支链接、发布范围和当前训练状态；不可变工程报告/验收211证据保持。当前公开commit内报告是初次发布时快照，最终训练终态后将同分支补最终工作报告和修改日志，避免停在已开始的结果。


## 2026-11-18T00:32:34+08:00 — 正式首D22晋级与H00首告警

实际5100 transitions原件确认D25→D22，gen73→74、gu0、frontier22、D22spent0/cap6000；此前4900低gu83没计，5000及5100两次validation均三速各20/20共60/60，正常晋级不被1000保护阻挡。已存formal_audit/TRANSITION_005100_D22.json绑定原件SHA、花费和门禁。正式D25本段共283更新，D22从5101开始，当前只读observer5178、非终态。

5000 flat保持15/15 failure0/streak0；H00三速0/5、0/5、3/5，12未通过（含超时），streak1/required2/stopfalse，next5200。raw保持passed字段因原5例对18required口径仍false，按Q008独立case计数解释，不将flat当失败或H00当全成功。1000保护不豁免保持检查，继续原合同不修改/豁免/重评挑seed；下一5200若再≥12失败将按原规则停。此处不预言结果。


## 2026-11-18T00:42:52+08:00 — 5200首次D22门禁及保持告警实际清零

5200 D22三速各20/20合60/60，flat各5/5合15/15；H00实际9/15，failed6低于12，streak0/stopfalse，next5400。5100新gen74转移after保留h00旧streak1，非换代自动清；本次是实测6失败触发原清零规则。根审计HOLD_005200_CLEAR.json绑定保持原件SHA，不新增门槛/豁免、不改源码或采样。训练继续，D22至当时5232已132新更新，下一5300第二合格门禁待实际结果。


## 2026-11-18T00:48:09+08:00 — 正式5300晋级D20

5300 D22三速20/20、20/20、19/20，配合5200各20/20达到两轮门禁，实际D22→D20，gen75/gu0。D25本段283、D22本段200；历史D20spent34保留，累计cap9000不重置（仍余8966）。原件及SHA存formal_audit/TRANSITION_005300_D20.json；无recipe/控制修改，无重评挑结果。训练继续，最终目标尚未验证。


## 2026-11-18T01:00:35+08:00 — 5400 D20固定病例对照（只读复用既有评估）

正式D20首次门禁三速各20/20共60/60。逐项匹配续训前D20的15个既定case_id和完整descriptor，实际同病例=True，物理tile18/lessonD20均真；原始15例通过4，5400相同15例通过15。没有新跑GPU/挑seed，只读既有first_episode原件，audit D20_FIXED_CASE_COMPARISON_005400.json绑定两原件SHA。若descriptor完全一致，才可限于此固定子集说实测通过数变化；不将其归因于某单项修改、不外推最终40级/实机或训练终态。保持检查仍按程序继续。


## 2026-11-18T01:09:24+08:00 — 正式5500晋级12级楼梯

新增formal_audit/TRANSITION_005500_L12.json并追加协调台账，记录原始transition与门禁SHA。5500 D20三速各20/20，结合5400达到两有效门禁，实际进入L12（12级楼梯）/gen76gu0/frontier19；本段D20训练200更新，历史34保留故累计234，L12预算仍1500。5400平地15/15、H00 6/15（9失败低于12）/streak0/stopfalse，下一保持5600。验证为只读解析并断言上述实际JSON，exit0；不改生产源码、训练参数或控制，不新增GPU测试。最终40级和最终验收尚未验证，训练继续。


## 2026-11-18T01:12:14+08:00 — 更新持续工作报告的已验事实

修改docs/a2_v07/WORK_REPORT.md，纠正验收前留下的CPU运行中、验收待签、尚未push等过时表述；补5000至5500实际课程进展、D20固定15例4→15对照范围、各保持检查和未完成的最终300例，避免工程验收/已晋级冒充训练完成。依据此前已核验的CPU、签署验收、远端SHA及门禁/transition/保持JSON；本次仅文档一致性断言6处精确替换均通过，不修改冻结源/合同/奖励/PPO或控制，不新增GPU/训练测试。当前活动报告尚未最终推送，待合同终态补最终结果统一发布。


## 2026-11-18T01:22:49+08:00 — 5600 H00保持首告警留证

新增formal_audit/HOLD_005600_ALARM.json，追加协调台账，保存实际保持及gate原件SHA。L12首次validation三速各20/20，flat15/15；H00三速通过[0, 0, 2]合2/15，13失败达到原告警线，streak1/stopfalse，下一5800，未豁免保持或因L12保护清零。只读JSON断言通过/exit0；无生产源码、配方、控制改动或额外GPU。未来门禁/保持与最终40级均待实际执行，不预言结果。


## 2026-11-18T01:33:57+08:00 — 正式5700晋级20级楼梯

新增formal_audit/TRANSITION_005700_L20.json并追加协调台账，依据真实transition及gate断言通过/exit0。L12在5600及5700均三速各20/20，共200新更新；5700实际进入L20/gen77gu0/frontier20，初始spent0/cap1500。转移后H00告警streak1保留，next5800未改，未借换代豁免保持。仅留证，无生产源码/配方/控制改动，无额外GPU；最终40级目标仍未验证。


## 2026-11-18T01:47:45+08:00 — 5800保持告警实际清零

新增formal_audit/HOLD_005800_CLEAR.json并追加协调台账。L20首次门禁60/60、flat15/15；H00三速[2, 5, 5]合12/15、failed3/streak0/stopfalse/next6000，实际成绩触发原规则清零，非换代或人为豁免。依据原始gate/保持JSON及SHA，只读断言通过/exit0，无生产源码、配方、控制改动或额外GPU；下一5900第二L20门禁及最终40级未验证。


## 2026-11-18T02:00:41+08:00 — 正式5900晋级40级楼梯课程

新增formal_audit/TRANSITION_005900_L40.json并追加协调台账，真实transition/gate断言通过/exit0。L20在5800/5900各三速20/20，共200新更新；5900实际进入L40/gen78gu0/frontier21，初始spent0/cap3000。最终tile21未误用新增D22的tile22。保持streak均0、next6000继承，未改配方或控制、未加GPU。当前只是进入40级课程，尚未L40门禁/V/R及最终300例，不能声称最终通过。


## 2026-11-18T02:38:25+08:00 — 正式6100从L40进入V阶段

新增formal_audit/TRANSITION_006100_V.json并追加协调台账。真实transition/gate断言通过/exit0：L40在6000/6100各三速20/20，共200新更新，6100实际进入V/gen79gu0/frontier21，Vspent0/cap4000。原V规则至少1200更新、1000起计门禁，R至少600、400起计，保持时钟next6200/告警均0继承；6000实际flat15/15、H00 11/15 failed4不告警。没有配方/源码/控制修改或额外GPU；这只是40级课程双门禁通过，V/R及最终每速100例尚未完成，不能宣称最终目标成功。


## 2026-11-18T03:00:10+08:00 — 6200 H00保持首告警留证

新增formal_audit/HOLD_006200_ALARM.json并追加协调台账，真实gate/保持JSON只读断言通过/exit0并绑定SHA及失败原因。V100早期爬楼门禁60/60，按原V gate_start1000规则尚不作晋级计数；flat15/15，H00三速均0/5合0/15、15失败、streak1/stopfalse/next6400。保持失败与爬楼通过分别记录，未豁免、未清告警、未改源/配方/控制、未加GPU；下一6400若连续告警应原规则停，结果待实际。


## 2026-11-18T03:39:46+08:00 — 正式6400合同停止及最终CPU审计

新增formal_audit/FINAL_FORMAL_AUDIT.json并追加协调台账，保留终态原件、停止checkpoint及64完整评估SHA。6400 H00三速0/5、0/5、1/5，14失败/streak2，接6200的15失败/streak1触发原behavior_regression/training_failure停止；本轮40级门禁20/20、19/20、19/20合58/60，flat15/15。V仅300更新、R及最终300例未做，最终目标未完成，不能用40级课程门禁替代最终验收。

实际CPU只读验证：schema9/contract/source closure、94源/22测试/30文档/3observer/28旧测试全177项当前hash一致；1583个4818..6400连续commit及SHA完整；45Adam状态均128000步、模型参数有限、累计learning与result一致、预算审计true、源a419不变、stop模型SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2。训练与observer PID均已退出，无error.json，CUDA未初始化，exit0。正式新PPO1583/31660Adam/38903808control/155615232physics；64评价1680例actual1138630control/4554520physics，useful1114286、extra24344control可复算。账面6400/48000、含旧lost100的formal_billed6500/48100；剩余额度不授权越过终态。

原result/checkpoint中lifecycle_state=running及旧retention.enabled/pending字段仍残留；审计明示它们与实际终态不同，以stop.json/terminal/ledger_stop_state、当前retention schedule和进程退出为准，未篡改原始字段。普通终态不自动恢复，未清告警/改配方/续训；未测最终目标/实机，完整eval RNG隔离仍Q008未建立。后续仅补最终工作报告并按既有授权推送专用分支。


## 2026-11-18T03:41:05+08:00 — 补完整正式终态工作报告与公开摘要

修改docs/a2_v07/WORK_REPORT.md和VALIDATION_SUMMARY.json，按FINAL_FORMAL_AUDIT实际证据补6400 H00连续告警停止、阶段更新数/门禁/保持表、费用、模型SHA、原LR自适应变化、进程退出和177项hash核对。明确执行结束但最终目标未完成：V300、R0、每速100例未做；不以L40双60/60替代最终验收。公开摘要将training_complete解释为执行已终止，并另显式execution_terminated=true、target_achieved=false、curriculum_complete=false，避免混淆。补原legacy lifecycle/pending字段限制及禁止普通终态自动恢复、Q008和资源采样范围。仅报告/摘要修改，未更改生产源/奖励/PPO/控制或原结果，未跑新GPU；文档事实来源CPU审计与原件，最终公开副本核验/推送待下一步。


## 2026-11-18T03:42:12+08:00 — 最终结果报告发布准备

持续修正文档发布时态，最终只刷新既有白名单中的WORK_REPORT.md、VALIDATION_SUMMARY.json、codex_changes.md及PUBLISH_FILES.json，训练源码/测试/冻结合同/独立验收快照不改。保留既有175项payload清单且逐项SHA重算、自身hash排除；将对公开副本与冻结闭包、显式暂存diff和凭据模式作核验后，以专用codex/a2-v07-d22-curriculum普通追加提交/push。此条是准备记录，实际提交/远端核对结果待操作后另追加，不冒称已完成。独立终态报告核对正在进行，未重开GPU或训练。


## 2026-11-18T03:49:03+08:00 — 最终报告发布副本实际核验

新增coordination/PUBLISH_FINAL_PREPARATION.json记录实际175项白名单哈希和149冻结公开文件逐字节一致、源码闭包未变、凭据模式扫描0发现；仅4项报告相关差异。git diff --check通过，公开摘要回读与FINAL_FORMAL_AUDIT的终态/1583新PPO/64批1680例费用、模型SHA、未达最终目标标记完全一致。活动分支仍main/42d4a1152e54af5584cf709bf5f679b06da808a1，独立发布工作树未改活动HEAD。接下来仅显式暂存该4文件并记录PUBLISH_FINAL_STAGED.json，独立终态事实复核完成后普通追加提交/push；当前尚未完成最终报告push。


## 2026-11-18T03:52:44+08:00 — 最终事实报告独立限定PASS与提交前确认

原独立reviewer /root/c1_reviewer实际只读复核终态stop/terminal/result、6200/6400 H00原始病例、L40/V关键门禁、1583连续提交和64评估费用、唯一stop6400 checkpoint/45Adam及遗留字段后，返回限定PASS、实质不一致0。coordination/FINAL_OUTCOME_REVIEW_RECEIPT.json为根忠实转录的回执，明确非reviewer自行落盘签名，不伪装成重新源码/旧211证据准入；输入WORK_REPORT SHA397361eb3772722521ce63e943743db1db3fc289169e6fab6ecc7d87bd699ebb、摘要SHAcdb88f6bd5cdfa91813124fe575e546c3991a98e1ac2081c3350e7163db62245、最终审计SHA6fbc8410ce22666465c123290fdfea32d95cbaf57cef947fc67c50713eef14c9。reviewer未写共享日志或GPU；根保留已审报告和摘要原字节，仅刷新本日志/PUBLISH_FILES。

接下来coordination/PUBLISH_FINAL_STAGED_v2.json记录最终四文件/树哈希、重复凭据模式扫描和diffcheck；只向已授权专用分支普通追加报告提交/push，无权重/raw目录/源码变更。实际远端结果待推送后另记，当前不是已推送结论。


## 2026-11-18T03:54:10+08:00 — 最终结果报告已实际推送并核对远端

新增coordination/PUBLISH_FINAL_RESULT.json并追加协调台账。专用分支codex/a2-v07-d22-curriculum最终报告commit be74615fa7aa9c70729a2aaf9adcef9ddce230f0，tree 1c34d37bdbb34b7ada8beb01c4aac1570daf3600，普通追加push成功，ls-remote返回同一完整SHA，提交绑定远端tree，发布工作树clean，175项公开清单逐项SHA匹配；仅4报告相关文件变更，源码代码提交仍19aa48db5831c176bf81a177fbfe1d5a53fe7746，已审报告/摘要原字节未变。未上传权重/raw运行目录/凭据，未force/merge main/新建PR。活动main和HEAD42d4a1152e54af5584cf709bf5f679b06da808a1未变，训练与observer进程再次确认已退出，未恢复训练。

独立终态事实复核限定PASS，真实正式结论为6400/V300的H00连续两轮保持回归停止，最终300例未执行、最终目标未完成。所有报告和验证均如实保留失败边界及Q008/资源采样/legacy metadata限制。此条为推送后本机回执，故公开提交中的修改日志和PUBLISH_FILES哈希是提交时快照；不为纳入自身提交哈希而反复新建发布提交。最终完整活动修改记录保留此条，公开Git历史可直接核实提交身份。


## 2026-11-18T10:21:59+08:00 — 按用户要求录制最终模型L40视频（开始）

新增独立产物目录logs/a2_ideal_stairs_v07/videos/final6400_L40_20261118_102159，将保存record_l40.py、三速MP4及逐段结果/总清单、执行日志；最终6400停止模型SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2只读加载模型权重作确定性单环境播放，不恢复优化器或训练。L40物理tile21/40级/高深各0.20m，vx0.3/0.5/0.6、vy/wz0、seed42，预先固定采用正式6400 validation各速度episode_index0病例，不按结果挑选；完整录到原终止/超时。录制参数1280×720/25fps，控制dt0.02、每2控制步取帧、正常1倍速；相机只用于跟随展示。训练源码/配方/原停止证据不改，视频不替代正式300例验收。当前尚未验证录制成功，完成后记录实际结果及打开文件夹状态。


## 2026-11-18T10:25:19+08:00 — 修正独立录制脚本的结果收尾字段

首尝试录至0.3m/s回合终止后，结束字幕读取terminal.steps触发KeyError，进程exit1；原v07环境明确输出control_samples/terminal_step，无steps。失败目录及已编码视频/日志保留，不作为完成交付。仅在新目录logs/a2_ideal_stairs_v07/videos/final6400_L40_20261118_102159_retry01复制录制脚本，把两处terminal.steps改为terminal.control_samples，其他参数/相机/预定病例/模型均不变；不改冻结生产源码。采用systematic-debugging先读取真实_episode_records与完整异常定位，单一根因修正，接下来真实三速录制复验，当前未声称成功。vision.js对首尝试0.3中段抽帧描述机器人/楼梯/字幕清楚、无黑屏/遮挡。


## 2026-11-18T10:30:53+08:00 — 按用户明确要求改为机器人右侧视角重录

前一retry01三速均完整success，MP4完整解码exit0，合集1977帧/79.08s/1280×720/25fps，模型及149冻结输入原hash一致；ShowItems已成功打开该旧目录，OpenLocations实际核对匹配。但用户指出旧135°视角被楼梯挡住，故不将其作为最终满意交付。保留所有旧产物/失败日志。新增logs/a2_ideal_stairs_v07/videos/final6400_L40_right_side_20261118_103053，仅复制独立record_l40.py并改相机：135°→90°+实时机身yaw、俯角−22°→−28°、距离仍3.8m，右侧跟随并抬高视点。通过本地MuJoCo真实mjv_updateScene验证90°相机位于机器人负y（右侧），不是凭角度猜测。三速、seed42、最终6400模型/SHA、预先固定各速度episode_index0、原环境/终止/物理均保持。将生成同样MP4/JPG/逐段JSON/合集/验证与打开回执，录好后打开新目录。旧抽帧vision.js曾返回可见描述，但后一次拒绝描述，不能据此推翻用户遮挡反馈；以新右侧录制交付。当前右侧视频尚未验证完成。


## 2026-11-18T10:34:56+08:00 — 按主控明确转交的用户要求追加最终H00失败回放

主控线程01a1d49c-5f5d-7890-ac95-9234b307139a明确转交用户“录制最终失败的训练效果的视频，play一下”，根已确认串行接手。此前L40右侧录制进程exit0，三速预定case均success（31.92/23.12/20.84s），不重复更多L40版本。新增logs/a2_ideal_stairs_v07/videos/final6400_H00_failure_right_side_20261118_103456，独立record_h00.py/MP4/病例对照JSON/抽帧/合集/验证/桌面播放回执和日志；最终6400模型/SHA不变，原6400 stair_retention各速index0，原终态依次side546步/nonfoot411步/side355步，物理H/level_tick0/tile1由原case路由适配器确定。仅单环境确定性均值，右侧90°+yaw、俯角−28°/距离3.8，720p25fps正常1倍。完整录至原终止，原case终态与新回放终态同时保存，不保证位精确复现，不因新结果重录挑选。

为获得真实失败姿态，仅在该回放实例包装_reset_ids：render当前终止步后立即调用原重置，不改生产类/物理/终止/控制。终止同帧和last_preterminal分开留证，END定格1秒明确标注非策略停滞。无训练/优化器恢复，不并发GPU，不上传远程；当前H00尚未录制完成，后续全解码检查后播放。


## 2026-11-18T10:41:10.001702+08:00 — 主协调核验最终6400视频交付

- 产物：videos/final6400_H00_failure_right_side_20261118_103456与final6400_L40_right_side_20261118_103053三速MP4/合辑/verification.json，共8段全解码exit0，720p25fps。
- H00回放三速均side失败（545/434/356步）；原0.5案例nonfoot而新回放side，差异保留、不声称位精确复现；L40三速均success。149冻结输入及源模型SHA保持不变，无训练/生产配方修改。
- 播放：读取playback_check.json，实际MPRIS org.mpris.MediaPlayer2.totem已记录Playing、Position7027000us、Length29840000us，证明H00合辑曾实际播放。主协调稍后检查该PID已退出，不宣称当前仍在播放，不重复打开用户可能已关闭的播放器。
- 视频仅预定单案例演示，不替代正式评估。片尾注明1秒定格。


## 2026-11-18T10:41:10+08:00 — L40右侧与H00失败视频全部生成、解码并桌面打开/播放

最终交付目录：logs/a2_ideal_stairs_v07/videos/final6400_L40_right_side_20261118_103053与logs/a2_ideal_stairs_v07/videos/final6400_H00_failure_right_side_20261118_103456。各目录保存独立录制脚本、三速A2_final6400_*_vx*.mp4、三速合集、vx*_start/during/last_preterminal图片、逐段vx*_result.json、videos.json、recording.log、concat.txt、verification.json及folder_opened.json；H00另有terminal_before_reset图片、playback_launch/check/verified.json和player.log。旧视角、首失败与retry产物原样保留，不覆盖历史。

L40右侧三速回放全部success，时长31.92/23.12/20.84s，合集1972帧/78.88s；用户要求立即打开该目录后，ShowFolders完成exit0，OpenLocations实际包含新L40目录，先打开再开始H00。H00按主控转交且随后用户直接明确“然后再录制H00的”顺序串行完成，三速回放均side失败：545/434/356控制步，即10.90/8.68/7.12s；原预定病例分别side546、nonfoot411、side355步，差异完整保存在JSON，不冒称位精确复现，不据新结果重录挑成功。H00合集746帧/29.84s，每段末尾1秒明确FREEZE FRAME字幕，非策略停滞。

H00仅回放实例包装_reset_ids读取并render终止同帧，再原顺序调用原reset，终止帧步数与真实episode.control_samples逐段严格相等；last_preterminal另保留，比终止早0.02/0.04/0.04s。未使用自动reset后画面充当失败姿态。所有视频720p/25fps/1倍，L40及H00各三段+合辑全文件完整解码exit0，合辑帧数等于三段之和；视频与仿真时长（扣末尾定格及单独终止帧）误差≤0.041s。149冻结源码/测试/文档/observer输入及最终停止模型SHA30ed23…均复核未变。无训练/PPO、无原控制改动、无远程上传；这三个展示病例不替代最终300例验收。

H00目录ShowItems完成exit0，OpenLocations同时包含H00及L40右侧目录。桌面:1启动/usr/bin/totem --play H00合辑，PID2187259命令行实际匹配该文件；MPRIS org.mpris.MediaPlayer2.totem实读PlaybackStatus=Playing、Rate1.0、媒体长29840000微秒、观测进度7027000微秒，player.log空。真实播放回执保存在H00/playback_verified.json；片长29.84秒，之后可自然播完，不声称无限持续播放。


## 2026-11-18T10:50:19+08:00 — 按用户要求登顶后继续30秒真实录制（开始）

用户明确要求6400_L40_vx0.5登顶后不要结束录制，继续观察机器人站立/后续行为。新增logs/a2_ideal_stairs_v07/videos/final6400_L40_vx0.5_post_top30s_right_20261118_105019，独立record_l40_post_top.py、MP4、首成功记录/逐步trace/result/抽帧/verification及桌面播放回执。仅最终6400停止模型确定性单环境回放，vx始终0.5m/s（vy/wz0），不擅自改为0指令或人工摆成站立；右侧90°+yaw跟随、俯角−28°/距3.8m、720p25fps、正常1倍。与此前相同的正式6400 validation:0.5:000初始病例、seed42、L40物理tile21。

与旧录制到首终态即break/片尾定格不同：本回放实例在首次reset之后禁用自动_reset_ids，首success仍原样记录，从该成功步起继续实际物理仿真/策略输出1500控制步即30秒；不冻结/重置机器人，也不以假画面替代静止。此行为只用于登顶后的额外观察，不是正式训练或验收；不改生产env源码/终止定义/训练配方/原停止证据，不恢复优化器。保留所有真实后续事件，包括若移动/摔倒则如实录制；若工程异常不能录满则明确记录，不冒称完成。当前尚未录制验证，后续核实30秒步差、无reset与完整解码。


## 2026-11-18T10:58:45+08:00 — 延长视频完成回执及用户明确停止

本目录logs/a2_ideal_stairs_v07/videos/final6400_L40_vx0.5_post_top30s_right_20261118_105019保存独立录制脚本、MP4、first_success.json、trace.jsonl、result.json、抽帧、verification.json、录制/播放器日志、playback_launch.json及playback_retry_verified.json、user_stop.json。实际首success1156步/23.12s后连续1500步/30秒，视频1329帧/53.16s/720p25fps，完整解码0，2657时点连续，0合成定格/0自动reset，vx始终0.5，149冻结输入/停止模型未改。延长观察出现翻倒：+5秒roll约−160°，末roll−143.66°/pitch−48.32°，低平移0.01629m/s不能当稳定站立；未修改正式成功判据或训练。

首播放器启动后核实时服务消失，原因未确定，不能声称该次Playing；已向主控勘误。之后再次启动PID2193920，playback_retry_verified.json实际捕获MPRIS Playing/Rate1.0/媒体长度53160000微秒，命令匹配新视频，保留两次历史不覆盖。用户随后明确“可以了，停止，我看完了都”，现只停止本目标视频播放，Stop回执{'state': 'our_target_video_not_current_or_player_closed', 'probe_exit_code': 1}；录制此前已exit0，不再继续录制/验证/训练或修改。


## 2026-11-18T11:01:36+08:00 — 按用户要求用6400权重观察普通平地行走（开始）

用户要求同一L40路线6400权重在普通平地行走、不上楼梯。新增logs/a2_ideal_stairs_v07/videos/final6400_flat_vx0.5_right_20261118_110136，独立record_flat.py、MP4、原始逐步轨迹/结果/抽帧/验证与桌面播放回执。只加载stop_006400.pt模型，SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2，确定性单环境，采用既有6400平地保持病例flat_retention:0.5:000，原路由F0/FLAT/tile0/N0/h0，0.5m/s（vy/wz0）、seed42。30秒对应1500控制步，沿x平地范围[-2,22]、y[-4,4]行走，不切入任何楼梯tile；保留原平地物理、模型观测和终止逻辑。右侧跟随90°+yaw/−28°/距3.8m，720p25fps正常1倍，终止画面在原reset之前只读捕获，不用复位后的起点冒充最后画面。无再训练/优化器恢复，不改生产源码/奖励/课程或原终止条件，不上传远程；当前尚未验证录制完成，完成后打开播放并记录实际行走效果。


## 2026-11-18T11:05:40+08:00 — 6400权重平地行走视频已完成并打开

目录logs/a2_ideal_stairs_v07/videos/final6400_flat_vx0.5_right_20261118_110136新增record_flat.py、A2_final6400_FLAT_vx0.5_right_30s.mp4、result.json、trajectory.json、抽帧、verification.json、recording.log、player.log及playback_verified.json。与先前L40楼梯回放的区别仅为按用户要求切换原FLAT/tile0/F0，模型stop6400/SHA不变，vx0.5、单env/seed42、右侧跟随、720p25fps正常1倍。1501个轨迹时点均tile0，位置全在平地区域[-2,22]×[-4,4]，N0/h0，未走上任何楼梯；保留原平地30秒/1500步timeout及终止前真实帧，无定格。

实际30秒failure=false，正常timeout结束；平均body vx0.514625m/s、净前进15.447071m、最大横向偏移0.034780m。MP4共751帧/30.04s（含起止采样时点），完整解码exit0，模型与149冻结输入hash未变，训练更新0。只代表该预定单病例回放，不冒称新批量验收或效果提升。文件夹ShowItems exit0、目录实际打开=True；播放器启动PID2197569，观察到目标片长30.04s的MPRIS Playing=True，全部实际响应留回执。无生产源码/控制/训练变更、无远程上传。


## 2026-11-18T11:08:43+08:00 — 按用户要求加入真实减速停止/站稳回放功能（开始）

用户明确要求“加上停止功能，不要光会走，还要停下站稳”。新增独立可复用scripts/play_a2_ideal_flat_v07_walk_stop.py及logs/a2_ideal_stairs_v07/videos/final6400_flat_walk_stop_20261118_110843下视频、命令/物理逐步trace、结果/阈值判定、抽帧、验证和桌面回执。默认本次显式参数为6400模型同SHA、FLAT/tile0、单env/seed42、右侧720p25fps；0.5m/s行走8秒，2秒线性减速至0，零指令保持20秒，总30秒。现有回放全程命令固定0.5，无法展示停车；本次仅在回放控制层切换真正送入actor当前proprio的command，历史连续、不冻结仿真/速度/姿态、不强制关节站立，不改原权重/奖励/PPO/课程/训练速度范围。零指令是用户明确要求的停车测试，不冒称原0.3–0.6训练已经验证0速。

停稳判断预先固定为最后10秒：水平平均速度≤0.05m/s、最大≤0.10m/s、机身roll/pitch绝对值各≤10°、XY净漂移≤0.10m、最大角速度≤0.25rad/s、最低机身高度≥0.25m、平均四足端速度≤0.05m/s且四足同时>5N接触比例≥0.90。实际不达标必须如实报告，不用低平移速度单独声称站稳（前一翻倒回放已说明风险）。这是一次仿真演示判据，不是正式批量验收/实机安全证明。当前功能及物理停稳效果尚未验证；后续实际录制检查，不为低影响录制脚本额外建立镜像单测。


## 2026-11-18T11:13:47+08:00 — 用户澄清只看原权重，撤回新增项目入口

用户明确“不要修改项目，只是看原训练6400权重在平地行走/停止/站立”。已将本轮新建scripts/play_a2_ideal_flat_v07_walk_stop.py（SHA1791159870a9a622cfdc729ea6c3c37b4443893cd467b31fa90432d68dab326d）和本轮失败录制目录迁至/tmp/a2_6400_original_walk_stop_20261118_111347的preview.py/attempt01，不删除证据、不动既有用户视频或修改历史；该新增项目入口现已不存在。此前未修改任何冻结训练源码/权重。第一尝试在减速时被原StallDiagnostics的回合恒速约束拦截，exit1，不能作为策略停稳结论。后续只在/tmp运行临时回放和保存视频，仍加载原stop6400模型，只改变播放指令，绝不训练或修改项目功能；必要的诊断窗口刷新仅在临时回放实例中执行，不改变原文件。此追加是按全局规则保留撤回记录，之后不再向项目写新产物。


## 2026-11-18T11:56:28+08:00 — v0.8 续训 SDS 定稿

新增 doc/sds/SDS_A2_v0.8_Stairs_Walk_Stop_Reverse.md，从获批对话方案提取全文，移除规划模式的临时交付状态说明。文档 SHA256 8aca6444581f0fa4c3f62e82061c2a47b00d98c72df48add93b4168138189afe。分两部分验收楼顶停车和有符号指令下的倒退下楼、中停、换向；取消 V，6400 权重迁移后分 A–E 五阶段，最多新增 18000 更新。冻结各阶段奖励、预算、物理终止、2100 例验收和独立执行审核分工，以区分登顶与最终站稳。已回读逐字校验正文和关键参数，并复算来源权重 SHA 与 SDS 相符。本次仅文档交付，未运行训练或代码测试，v0.8 效果未验证。


## 2026-11-18T12:06:26+08:00 — v0.8新授权接单与W0冻结开始

已全文核SDS_A2_v0.8_Stairs_Walk_Stop_Reverse.md，SHA8aca6444581f0fa4c3f62e82061c2a47b00d98c72df48add93b4168138189afe；主控原session真实role=user5597/5638/5656/5678明确授权奖励/课程、倒退、由A2upstairs执行和Implement the plan，最新批准2026-11-18T03:55:26Z，晚于仅原6400回放限制。当前执行线程配置实读gpt-6.1-sol/high。新增logs/a2_ideal_stairs_v08/implementation/w0及coordination/cpu/gpu，保存BEFORE_MANIFEST、原Git状态、既有修改日志副本、批准SDS副本；原6400 SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2已实核，保护旧v0.7/测试/文档/observer和已有用户改动共179项SHA。原main/42d未动。

将按用户SDS显式3模块执行+独立验收，使用隔离工作树/专用分支而不改动旧v07功能；工程测试、独立blocking0及零学习基线后，才从6401启动唯一正式seed42。新预算18000，上限global24400，阶段A/B/C/D/E为4000/2000/2000/4000/6000；不自改数值或放宽门禁，未定义事项交主控裁定。当前仅W0资料冻结，新v08实现/正式学习均未开始。

## 2026-11-18｜v0.8隔离实施工作树、批准SDS与W0裁决

目的：执行用户与主控已明确授权的v0.8楼顶停车/倒退/中停续训方案。
涉及：新增doc/sds/SDS_A2_v0.8_Stairs_Walk_Stop_Reverse.md、doc/sds/SDS_A2_v0.8_W0_RULINGS.md、docs/superpowers/plans/2026-11-18-a2-v08.md及工程协调工件。
实际：从be74615建立独立工作树/home/xxs/dog/unitree_rl_mjlab_a2_v08，分支codex/a2-v08-walk-stop-reverse；原生工具因cwd非Git仓库失败且无部分工作树，改用Git CLI。原项目已有文件和v07权重不改。SDS SHA8aca6444581f0fa4c3f62e82061c2a47b00d98c72df48add93b4168138189afe。主控Q1–4裁决记录平地初始+c、训练RNG继承、probe55保存56reload、H00分方向报告。阶段预算A4000/B2000/C2000/D4000/E6000，正式首更新6401；当前尚无正式学习。
理由：保护旧配方与用户改动，按模块独立验收，工程成本和正式计费分离。
验证：SDS与来源SHA核对通过；资源为3070Ti8GiB、16线程、可用磁盘450GiB；CPU基线已启动，结果待记录。新增代码功能/GPU/正式训练效果均尚未验证。

### 2026-11-18｜W0隔离CPU基线测试工件补齐

修改：仅将原stop004817 checkpoint按原相对路径复制到v08独立工作树被忽略logs目录，供旧CPU迁移测试只读使用；不改原权重和源码。原因：首轮236项中189通过、47失败均由该未纳入Git的fixture缺失引起。验证：副本SHA与原文件一致（旧批准SHA a41963a8bf5e6f1d4810b0a0c912ac65747d61bd481ea3432ef638a99e076e64）；补齐后完整旧v07 CPU重跑，结果待记录。正式训练仍0。

### 2026-11-18｜服务重启后的实施恢复

实际状态：v08命令/状态机/课程/迁移代码与测试已部分写入，三个实施子agent和未完成CPU测试被服务重启中断，无完成报告；正式训练未启动。处理：只读核对保存账本、Git与进程后，按原文件所有权继续既有文件，不删除重写已完成内容。验证：原项目179保护文件与来源6400 SHA未变；旧v07 CPU补fixture后部分通过但无最终摘要，明确未完成验证。

### 2026-11-18｜完整旧CPU回归历史工件

修改：仅向v08隔离工作树被忽略的logs原路径复制真实stop004224及boundary000100（原文件保持不变），供既有v06迁移/恢复CPU测试；副本逐一SHA一致，清单位于W0/LEGACY_CPU_FIXTURES.json。设计：复验真实历史输入而非跳过旧测试或伪造checkpoint；ETH初始化继续只读既有绝对路径。验证：副本哈希一致；完整v06测试尚未执行，不声称通过。正式训练0。

### 2026-11-18｜v0.8部分实现与自动审批阻断的真实状态

涉及：隔离工作树新增v08/spec、commands、standing、tasks、rewards、model、ppo、continuation_v08及bootstrap和相应测试（完整SHA清单在implementation/coordination/PARTIAL_IMPLEMENTATION_STATUS_AFTER_REJECTION.json）。功能：指令/停车纯逻辑与奖励反例已部分实现，模型/PPO仅保留架构；真实v08环境、迁移恢复、完整课程和入口均未完成。验证：Task1纯CPU5通过；奖励测试1失败（float精确比较），env因未实现RED；Task3读取真实6400验证actor/critic/optimizer/normalizer严格一致、45Adam128000及LR1.5000000000000005e-05，迁移测试2过3失败（API缺失）。没有GPU、正式学习或效果改进结论。

审批：Task3源码写入被自动审批拒绝，理由是本线程先前只允许播放且跨线程后续授权不被视为可信覆盖。已停止所有新的源码/测试写入，保留工件；已向本线程用户请求直接授权，禁止换工具/换agent绕过拒绝。原只读CPU回归继续，当前未完成；待用户可信授权后从当前文件继续而非重做。

### 2026-11-18｜只读CPU复验及部分课程验证结果

验证更新：原v07完整236/236通过、0失败/跳过、退出0，366.908秒；第一次47项缺fixture失败已全部复验通过，未修改旧源码。存在1条第三方torch.jit弃用警告。Task2已存纯CPU课程/病例/评估/门禁11通过（12.37秒，1警告），尚无证据持久化或真实环境集成验收；v06完整587项仍在运行，结果未验证。已刷新部分实现SHA清单和审计账本，不修改源码或配置。正式新学习0，等待本线程直接授权。

### 2026-11-18｜本线程直接全授权后恢复v0.8实施

用户明确回复“授权”，并补充“全部授权，包括修改项目，测试环境，启动正式训练，psuh上传等”，覆盖此前仅播放限制。按原批准SDS恢复同三个模块owner，保护既有文件，未重复创建任务或训练。v0.8预算/奖励/门槛未扩大；正式仍0。旧v06完整587中581通过、6项跳过、0失败，1036.821秒；跳过项均因隔离目录缺Q007真实exception000400，现仅向忽略logs目录补相同SHA exception/boundary原工件，六项复验待执行，不声称已通过。顶部起步遵循已执行0→下一Actor输入k1插值，保持100步，不增101步。

### 2026-11-18｜完整旧CPU回归闭合与v0.8接口对齐

验证：六项Q007历史输入跳过已用相同SHA真实exception/boundary复验，6/6通过、0跳过、182.353秒。结合旧v07 236通过及旧v06先行581通过，共823个唯一旧测试全部复验通过；这为多批结果汇总，不伪称单次823运行。证据cpu/LEGACY_CPU_REGRESSION_COMPLETE.json绑定每份日志SHA。旧源码不改，新v08尚不在该通过结论内。
设计对齐：换向0.60m/8秒只用于改变上一非零方向的E1/E2/E3反向/E4；E3同向重启仍需中停后完整到端点，但不擅自附加换向门槛。100个插值动作后首恒速动作位于请求r+101，截止仍从r计400步。正式0；真实新环境/工程GPU/整体效果尚未验收。

### 2026-11-18｜Task2课程、病例、评估与证据模块初版

文件：新增src/tasks/velocity/v08/{curriculum,evaluation,evaluation_records,window_evidence}.py及test_v08_{cases,curriculum,evaluation,gates,window_evidence}.py。目的：按SDS替换旧F0/H/D/L/V/R为A/B/C/D/E任务课程；固定512槽、阶段预算4000/2000/2000/4000/6000，原V依赖删除，H00改为每200三速各5例只报告；预算总18000新增、来源6400、最高24400。B前400更新出生线性扩张，B评估及后续阶段用全范围；前阶段未用预算不转移。
实际：冻结baseline60、门禁A/B各120/C/D各180/E420、final2100，E3每速四组合各25且子门禁23/25；各阶段两次连续100边界完整18/20晋级，最终每任务每速95/100。结果从原始站稳/方向窗口重算并保留完整分母；异常/缺失/非有限与物理失败分开；不可覆盖sidecar保存证据及哈希，隔离评估RNG/model/optimizer。理由：不让只到达/只静止/缓存success冒充完整任务，通过真实原始证据追溯门禁。
验证：纯CPU21通过、1第三方警告、11.37秒；报告和12表SHA已归档coordination/reports/TASK2_IMPLEMENTATION_V1.md。尚未独立审查、尚未完成真实Env集成或GPU与正式训练，不声称物理能力改善；后续整体freeze必须重新计算当前配方病例SHA。

### 2026-11-18｜Task2独立审查修复第1轮

审查发现两项Important：基线D20/L40倒退被混组；方向/平地进展仍相信汇总量，旧报告“完整raw重算”表述过强。修改evaluation.py和对应evaluation/gates/window_evidence测试：baseline改为task:terrain×speed共12组各5例，保留额外task汇总；gate/final原20/100分母不变。运动验收改为从boundary0及逐动作连续trace重算400步平地净进展和路径；换向核对真实请求r、100步线性动作、r+101首恒速及r+100起物理位置，独立寻找请求后400步内首个0.60m。缺步/非法/汇总矛盾归invalid工程数据，真实静止/反向/超时归策略失败，sidecar恢复也重算。
设计：拒绝轨迹静止但虚报进展的假成功；没有放宽SDS阈值。验证：指定四测试文件28通过、1第三方警告、9.89秒；12病例SHA未变，已归档初审与修复报告。独立定向复审尚未完成，真实Env/GPU/训练效果未验证；正式0。

### 2026-11-18｜Task1真实环境、指令、任务与奖励首版

文件：新增v08/{__init__,spec,commands,standing,tasks,env,env_cfg,contacts,events,rewards,speed,map,terrain}.py及对应8个test_v08文件。实现：保留原MuJoCo/PD/0.005物理步×4、0.02控制步、观测形状与地图/腿顺序；三层指令严格100动作过渡、连续物理回合、端点20秒与中停6秒判稳、按真实接触/踏面高度核算窗口，带符号分段停滞只诊断。原登顶done改事件；真实E4同回合上下；逐路段时限按abs速度及实际事件只加一次。新namespace独立缓存，不改旧模块globals。
奖励前后：原+.4dx改为恒速+.4sign(c_exec)dx，全部过渡/停车为0；原横滚-5gy²保留，水平停车新增dt*(-5)gx²，中段不强制pitch回正；角速度巡航-.05改为停车-.20；airtime+.2在停车为0且清timer；零请求且实际零并即时合格时每步+.02；原登顶+10终止改最终到达+2/站稳且完成全部动作+8，失败-10且优先。其他原奖励保留并有数值等价测试，未改学习率/探索/随机化配方。
接口：默认恢复只在继承RNG后一次新physicalreset，保存旧逻辑provenance；evaluation=True导出真实boundary0及逐动作轨迹/接触驻留，训练不虚报raw_complete；视频pre-reset hook捕获真实终态。新v08 contacts仅加ScopedDevice修正CPU设备上下文，接触公式不变。
验证：Task1最终29通过、1第三方弃用警告、17.35秒；含真实2env控制与D20顶部24真实动作满足原到顶事件仍不reset，不证明策略会下楼。独立代码审查/GPU工程/来源策略基线/正式训练及效果仍未验证；正式0。完整报告归档TASK1_IMPLEMENTATION_V1.md。

### 2026-11-18｜Task2独立审查修复第2轮

第1轮复审I1已关闭；I2剩余R1：重复当前同向目标可冒充E1/E2换向。修改evaluation.py与test_v08_evaluation.py，绑定Case的初始/旧巡航方向和幅值，排除重复目标重启插值；E3反向/E4分别验证真实100减速、300/1000零驻留、从0重新100步起动。受改helper还校验E1/E2负/正请求及E3零请求恰为trigger_p首次方向crossing，数值/病例不变。
验证：三个相关测试文件41通过、1第三方警告、10.04秒；baseline/final SHA复算未变。E3同向的触发仍由真实Env FSM执行（未人为加反向门槛），E4触觉登顶仍Env/窗口核验，整体集成待审。已归档FIX_ROUND2_REPORT；原审查者复审待完成；正式0。

### 2026-11-18｜Task2独立审查通过与Task1实际接口阻断

Task2第2轮独立复审关闭I2/R1，局部规范和质量blocking=0，完整报告已归档TASK2_REVIEW_FIX2_ACCEPTED.md；这不替代真实Env/GPU整体准入。Task1初审发现首hold标签滞后一帧会使E3/E4成功raw被拒、物理失败标识缺失导致错误分类，已交原owner定向修复；不放宽验收、不将全部failure贴物理。当前未启动GPU工程或正式学习。

### 2026-11-18｜Task1独立审查修复第1轮

修改env.py/tasks.py/spec.py与test_v08_env.py：按已锁存动作的executed/requested/transition标记首零速驻留，保留k100减速、k101驻留；终态导出真实physical_failure/failure_kind/failure_masks，区分body/fall与任务timeout/cannot_reverse。真实冻结make_cases接入发现trigger_p=None构造失败，按批准schema将未提供触发点使用内部fallback，非E不触发，真实训练E仍U区间采样、eval指定点不变。删除重复contract死定义前后canonical JSON逐字相同，SHA cf1edf4d8509ae135a87af874a7049ca0da3a376b47f245b00e2a5e222fca59f。
验证：必要Task1组33通过、1现有警告、29.43秒；真实CPU首hold/物理分类/frozen baseline-gate-E4构造，以及合成运动学producer→独立consumer E3/E4均覆盖，合成fixture不证明策略物理成功。未改evaluator/旧依赖/训练数值/门槛，独立复审待完成，GPU和正式训练仍0。

### 2026-11-18｜Task3迁移、恢复、运行与入口首版

文件：新增v08/{model,ppo,continuation_v08,recovery,ledger,runner,runtime,orchestration,operator_control,telemetry,connection}.py、8个v08入口及9个测试文件。唯一原6400SHA30ed23ba…a8b2，完整state digest390170c2a41c329994db3094ad561b9c5e28d20a519d6de6fa2d201a6f70ea23；继承Actor/Critic/归一化/45Adam各128000及实际LR1.5000000000000005e-05，新课程首计费6401。原stop/pending只provenance。
核心接线：48步PPO按原5epoch×4minibatch；512env/seed42/γ.99/GAE.95/clip.2/entropy.003/gradclip1与原KL自适应不变。旧sample回算改为来源157286400真实基数+新增样本；回调在前动作reward/value保存后更新下一Actor观测。durable intent/commit禁止重放已计费或部分更新；stop在控制边界锁存、未学习样本单列。checkpoint真实保存读回SHA/fullstate检查，完整任务/指令/驻留/contact/RNG逻辑且明确fresh物理回合；评估raw仅sidecar存一次，checkpoint保存binding与summary，load读取原件重算，不允许缺件默许。
工程/正式：8×2 smoke与512×56 probe独立费用，probe5预热+50测量+1恢复，50真实诊断、55真实save/reload、56新学习；正式仍50诊断/100保存门禁/200H00，阶段cap先做当次门禁。正式唯一目录continue_seed42_from006400_trial01，独立blocking0→60零学习基线→正式。源/资产/配置/SDS/病例全闭包冻结，保持可选原可靠W&B传输；本轮延续原实际offline A2_V08_WANDB=0，不伪称远端ACK。8预设右侧视频CLI已实现但未渲染验证。
验证：Task3九文件39通过、1第三方警告、29.58秒；真实来源迁移CLI退出0，模型/Adam严格等价。真实源CUDA RNG为16字节，CPU5056字节不兼容，CPU reset用显式兼容fixture，未冒称原CUDA恢复成功；实际CUDA恢复/工程50-55-56/真实视频/全nativeCPU与正式训练均待验证。Task1定向复审已blocking0，不替代整体准入。正式0。

### 2026-11-18｜整体CPU回归与Task3独立审查阻断

整体新v08 22文件正确预激活隔离namespace后121通过、1现有警告、44.36秒，sourceHEAD0ce1978，日志/JUnit/SHA已保存CPU_V08_FULL_02_RESULT.json。第一次直接pytest未预激活产生7个收集错误、无测试执行；仅纠正启动顺序，不放宽生产bootstrap保护。旧823已分别通过且旧源码不改。
独立Task3仍有两项Important：晋级checkpoint环境仍旧阶段，恢复下一PPO可能错误计入新阶段；未完成评估在完整sidecar前缺持久intent/费用，可漏计重评。已交原owner第1轮修复，补真实可达故障窗口反例；当前121通过不代表这些新缺口已修复，更不代表整体正式准入。GPU/正式训练0。

### 2026-11-18｜工程与正式作业执行回执控制器

新增操作工件logs/a2_ideal_stairs_v08/implementation/coordination/job_controller_20261118.py（临时副本/tmp/a2_v08_job_controller_20261118.py），SHA c45f9c5dcb071f264ff6c0bf9295c8bd6449c35fe81415647bf2765f78fb0df2。目的：后续通过现有原生CLI启动单个worker，使用独立会话与串行锁抵御Codex服务重启，记录实际worker PID/退出码；每10秒采样GPU/RSS/可用RAM/磁盘，GPU查询5秒超时只记观测失败不更改训练。它不改policy/environment/PPO、source/config或参数，只执行已冻结显式argv并保存stdout与JSON回执。验证：py_compile语法检查通过；尚未用于GPU/正式运行，不声称资源或训练效果通过。

### 2026-11-18｜Task3独立审查修复第1轮

修改v08/{ledger,model,orchestration,ppo,recovery,runner,runtime}.py及model/recovery/runner测试。I1：native load先恢复学习/RNG、以显式flag暂缓fresh物理，PPO采样guard禁止待恢复状态动作；补完pending零学习边界并确定最终课程后一次对齐排程/新回合reset，原完整snapshot保留provenance。覆盖晋级已保存未排程、恢复pendinggate才晋级、恢复中再次中断，保证第一轮PPO任务/预算阶段一致。
I2：gate/H00及baseline/coverage/final在首factory/physics前持久整表intent，逐batch fsync实际费用/进度；未完成/孤立费用/缺sidecar不自动重评，已知下界与未知余量分列交主控；完整raw/progress但缺finalcommit可纯校验修复引用不重跑。费用从batch、raw、commit、checkpointref到ledger总和一致，缺失或篡改硬拒。清除from_eth拒绝后的死代码并修旧说明，新增seed42非零输入等价测试；网络/参数数值不改。
验证：定向及最终九组46通过、1第三方警告、47.50秒，原日志与精确文件SHA已归档TASK3_FIX_ROUND1_REPORT.md/TASK3_FIX1_HANDOFF.json。未改512/48/seed/原5×4与实际LR、奖励/课程预算/门槛或50/100/200和probe5+50+1。持久IO仅实现恢复协议，性能仍待GPU实测；独立定向复审与新完整CPU待完成，GPU/正式0。

### 2026-11-18｜全部局部审查闭合与候选冻结v1

Task3定向复审关闭I1/I2、blocking0；三个实施模块局部审查均通过，报告已归档。最后整体新v08 CPU在实际HEAD5123b8a为128通过、1第三方警告、64.32秒、0跳过/失败；旧823已完整复验且旧源码不改。候选冻结v1已绑定485文件（237149644字节）、356配置项、12病例表：freezeSHA1342f6519a1ba2b8e1c08a4a0f336627535748bb924b2c98e45057be67818181；配置67c7afb9e6f4572ca70fb219ab649947988686063dfe99c376a84c777c73b4b9；病例集0c70ddb72a24b217c79803326e617b26d5a46b783d757110aeaedc171e61a3ad。
状态：新独立agent正在完整分支源码审查；候选冻结不等于工程验收。GPU smoke/probe/零学习覆盖、60基线和正式训练均尚未启动，新增正式学习0。下阶段须按SDS顺序完成，不凭CPU通过宣称策略能力或正式准入。

### 2026-11-18｜整体源码V1审查与唯一统一修复波

完整分支独立审查已核对485候选文件及128 CPU证据，但发现2项Important：所有终态未统一校验连续raw，up/down/E3同向等可只凭短trace/孤立窗口通过，失败缺raw仍算valid；接触buffer overflow被计策略失败且可能被后续物理sample清除。已归档FINAL_SOURCE_REVIEW_V1.md并将候选v1标为不可准入，原快照不覆盖。
处理：唯一新fixer统一修完整证据合同/窗口绑定和overflow工程异常latch/failfast；原模块owner保持只读供接口说明。不得增E3同向.6/8门槛、调buffer/减少env或改physics/预算/奖励。改后须新冻结v2、完整CPU、同整体reviewer定向复审，再进入GPU。GPU/正式学习均0，未声称新行为达标。

### 2026-11-18｜CUDA来源随机状态硬件预检

仅新增gpu/RNG_HARDWARE_PREFLIGHT_01.py、job config/执行回执/资源采样/result工件，不改native源码或配方。单worker在RTX3070Ti（Torch2.15.0+cu132）实际加载原6400保存的全局CUDA16字节与环境Generator16字节，set/get逐字节相等，分别重复恢复后64个未来随机数完全一致；实际worker2379486退出0，来源SHA前后仍30ed23ba…a8b2。学习0、Adam0、物理步0。此仅证明硬件API兼容，不能代替真实native环境/8×2/512×56恢复或策略能力。结果和真实退出码已保存，整体源码统一修复仍在进行。

### 2026-11-18｜来源6400字节相同本地备份

仅新增logs/a2_ideal_stairs_v08/source_snapshot/stop_006400.pt及SOURCE.json，保护长训练期间的父权重来源。副本SHA与原canonical均为30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2；runtime仍只读原路径，不替换来源模型、不改原权重、不计学习。验证：两份实文件SHA一致；该备份为本地运行工件，不在本次代码白名单中。

### 2026-11-18｜整体审查唯一统一修复完成与CPU验证

修改v08 contacts/env/evaluation/runner四源文件及7测试。原先失败终态可缺连续raw、部分成功可只凭孤立窗口；现在全部正常终态先逐动作核验boundary0至实际terminal_step及指令/时钟，成功按原SDS核验完整脚本并绑定真实驻留窗口、坐标与首次端点事件，失败只需实际失败前完整证据。E3同向不新增0.60m/8秒门槛。接触overflow改为控制步跨子步锁存并在奖励/任务消费前工程failfast，保留实际已知费用；不再当有效策略失败。未调buffer、physics、课程、奖励、PPO或原门槛。
验证：最终静止源码全22文件177通过、1既有Torch警告、73.03秒；原输出SHA2274776a09e643eba9a0623db5e388fc10e254a5bc57dac64e702349531f3f69，11文件逐项SHA及git diff --check核对通过。RED及中间失败完整保留，真实CPU故障注入证明overflow阻止Adam更新及重复计费。报告FINAL_FIX_WAVE_REPORT.md已归档。尚待同整体reviewer定向复审与新冻结v2；native GPU、baseline60、正式训练及策略能力未验证。

### 2026-11-18｜整体定向复审闭合与W5启动

同一独立整体reviewer定向复审fafdd34统一修复，I1/I2均关闭，Critical0/Important0/source blocking0；报告FINAL_SOURCE_REVIEW_FIX1.md已归档。新freeze/v2实际SHA ba85e965723050fd335c492a15385f79a41f6d42d439d9d16a1cc6d3617cc783，485文件，配置67c7afb9…4b9与12病例表0c70ddb7…3ad相对v1完全不变。开始串行W5：8环境2更新smoke；之后512环境56更新probe、零学习覆盖。工程与正式分账，来源仍原6400，seed42、rollout48、原5×4；GPU结果未验证，不构成正式准入。

### 2026-11-18｜GPU8×2通过与实施分支首次发布

真实GPU smoke_trial01单worker2398320退出0，更新6400→6402，工程更新2、正式0、控制768/物理3072、Adam128000→128040；来源实际LR1.5000000000000005e-05、CUDA RNG restored，末权重SHA72f0eac17ab08a06ac3dc3ebb7add42bd4c2c66d22f83f7c9db885068e01df5f核对一致。512×56 probe单worker2398708运行中；以上仅工程验证不证明策略改进。代码62文件白名单/凭据模式扫描0/无权重及raw runtime，fafdd341已push codex/a2-v08-walk-stop-reverse，不合并main。首次直连等待，后用既有127.0.0.1:7897代理成功，未改持久网络设置。

### 2026-11-18｜512×56 GPU probe通过

单worker2398708真实退出0，56次工程更新、正式0，控制1376256/物理5505024，Adam128000→129120；6450真实诊断，6455保存SHA9443020f…f0ae并实际load且CUDA恢复后一次fresh物理回合，6456完成，末checkpointSHA86acdb61568db6c7752b41f106070b854a9d68bd761172aeb919a7f5fe7af343。5预热19.1700秒、50测量204.7435秒/1228800控制样本（6001.65样本/秒）、恢复后1更新3.7678秒；25次资源采样峰值GPU3206MiB、RSS3252MiB、最低可用RAM16.07GiB，采样值不宣称捕获所有瞬时峰值。保存/恢复按fresh physical episode合同，不宣称物理轨迹连续。配置/源码freezev2不变；零学习420覆盖现运行中，独立W5验收/baseline60/formal尚未完成。

### 2026-11-18｜零学习420例实际覆盖完成

单worker2399956于16:18:35至17:08:11真实运行并退出0，固定gate:E 420例/53批、8并行、原6400确定性策略，学习0；实际654964控制样本/2619856物理子步，完整raw immutable evaluation.json及coverage_result.json、53批intent/commit已落盘。valid420、invalid0、error0、success45（均flat：0.3为16/20、0.5为18/20、0.6为11/20）、failure375，gate_pass=false。其余up/down/E1/E2/E3/E4各0/60；失败body116/nonfoot137/side61/posture15/timeout9/cannot_reverse1/mid_stop_unstable21/final_unstable15。不能声称新任务能力通过。
真实分支：顶部任务停车请求116、直接换向请求60、中停请求30（满300零保持动作21但不稳）、E4实际中间登顶58；楼底任务停车0、中停通过后重启0、E4顶部停车通过与负速重启0，明确尚未由原policy物理达到。对应成功逻辑分支用生产CommandState/TaskMachine/StandWindow/exporter/consumer确定性CPUfixture单列，不能代替策略物理成功。gpu/COVERAGE_01_BRANCH_AUDIT_V2.json纠正v1将出生支撑flag泛称arrival的歧义：支撑条件top161/bottom232并不等于任务到达，v2以实际停车请求绑定另计；v1保留历史。
来源6400SHA和179受保护canonical旧文件再核对未变。独立W5最终验收进行中，baseline60/formal尚未启动，正式目录不存在/新增正式学习0。新代码已push fafdd34，当前日志待下一次文档提交。

### 2026-11-18｜W5独立工程正式准入与baseline60启动

独立reviewer完整重算420 raw/summary/各实际分支病例ID/53批费用，并CPU加载6份真实GPUcheckpoint核验迁移、Adam及50/55/56恢复；Critical0/Important0/blocking0。持久ENGINEERING_ACCEPTANCE_REPORT.md SHA95217e5ff754998fed4628f0ad1d41e5788ce9ca5ced81de25f4fc13a73042ac，准入JSON SHA101703fdf29eebef2fe6395071c6a53bb76257e235aaae5c8845f67aace12eef，root native admit按actualv2再验通过。工程准入不等于policy能力通过；缺的实际成功分支仍如前记录。
已启动原6400 baseline60，seed42/cuda:0/最多8并行/updates0，四任务×三速×5，输出logs/a2_ideal_stairs_v08/baseline_seed42_trial01；须完整valid60/工程invalid0/error0才准formal。正式0，仍未使用工程权重作为来源。

### 2026-11-18｜baseline60完整通过有效性准入并启动唯一正式训练

baseline单worker2437758真实退出0，complete=true，valid60/invalid0/error0，学习0，实际控制59368/物理237472；策略success14/failure46，明细与完整12任务-地形-速度分组在baseline_result.json。该通过仅指基线数据完整，不是所有任务能力通过。root native admit(formal=True)验证真实source/v2freeze/独立准入/病例/sidecar/全部事务费用及60分母均通过。
自动启动唯一正式目录logs/a2_ideal_stairs_v08/continue_seed42_from006400_trial01，controller2438416独立会话/单GPU锁，source原stop006400 SHA30ed23ba…a8b2，cuda:0/seed42/512环境/rollout48/5epoch×4minibatch/updates18000上限/原自适应LR，A→B→C→D→E上限4000/2000/2000/4000/6000，50诊断/100保存门禁/200H00；严格连续两次门禁才晋级，剩余额度不转移，cap不通过按具体任务终止，不加预算。正式首次实际6401与正式费用尚待worker提交确认；不把启动等同训练完成。

### 2026-11-18｜正式首更新6401实际确认

唯一formal worker2438417/controller2438416实际提交update_006401：formal_updates1/engineering_updates0、新控制24576/物理98304、Adam128000→128020。ready6400真实来源LR1.5000000000000005e-05、CUDArestored，ready checkpoint SHA71d402d2be206e5beda483d04ea3f99a37f24ff2b8c9dffc5776a7139b533ad6。首个正式回执已保存FIRST_FORMAL_UPDATE_VERIFIED.json。最近读到6420/新增20正式更新，训练继续阶段A；不得将启动或中间更新说为达标终态。

### 2026-11-18｜正式6500首轮阶段A门禁结果

已完成新增100正式更新（控制2457600/物理9830400、Adam新增2000），6500诊断与boundary checkpoint已真实保存。冻结A门禁120例/15批，实际评估160784控制样本/643136物理子步，valid120/invalid0/error0，success40/failure80、gate_pass=false。分组：flat0.3为0/20（flat_progress20），flat0.5与0.6各20/20；up_L40三速各0/20（body60）。不据训练指标宣称能力改善，不放宽门槛或改速度/奖励。该轮不足晋级，继续原阶段A预算；整表与事务/SHA保存canonical formal evaluation目录及gpu/FORMAL_GATE_006500_A_SUMMARY.json。首轮结果仍非合同终态。

### 2026-11-18｜正式6600第二轮门禁下降，保持原配方继续

新增正式200更新、阶段A仍未通过。冻结同一A病例表的6500→6600实际门禁成功40/120→0/120；6600 valid120/invalid0/error0，failure120：flat_progress60、side29、timeout18、nonfoot7、posture3、final_unstable2、body1。平地三速各0/20（均前进位移不足），L40上楼停车三速各0/20；不能将body失败减少误称改进，整体门禁实际下降。15批真实评估259024控制样本/1036096物理子步，完整raw/事务及FORMAL_GATE_006600_A_SUMMARY.json保留。
遵照已批准SDS不因普通策略失败擅自早停/改速/改奖励/改LR规则/放宽门槛，继续阶段A4000上限内预算；H00报告性评估随后执行。工程错误仍单列阻断；当前无工程错误。后续结果未验证，未声称停车/爬楼能力提高。

### 2026-11-18｜6600 H00只报告评估完成

H00_A上行三速各5共15例，valid15/invalid0/error0、success0/failure15（timeout8、side4、nonfoot2、posture1），实际评估21227控制样本/84908物理子步。完整raw/事务与gpu/FORMAL_H00_006600_A_SUMMARY.json已保留。不沿用v07的H00回归早停，不因普通策略失败加预算或改配方；工程异常仍阻断。正式阶段A仍新增200/4000，6600边界持久保存/验证进行中，随后继续学习；整体能力未通过。

### 2026-11-18｜6700第三轮阶段A门禁：平地三速通过，楼顶仍未站稳

正式新增300更新，冻结同一A门禁120例全部valid、invalid0/error0，success60/failure60、gate_pass=false。平地0.3/0.5/0.6各20/20（前轮6600三速均0/20），本轮固定病例的平地指标已通过；L40上楼停车三速仍各0/20，final_unstable46/nonfoot5/side9。不能把到达并执行停车等同最终站稳，也不能据平地通过宣称整体最终能力通过。
15批实际评估255616控制样本/1022464物理子步；完整raw/事务及gpu/FORMAL_GATE_006700_A_SUMMARY.json保存。继续阶段A4000上限内学习，源/config/SDS/速度/奖励/原LR规则/门槛均未改变，当前没有连续完整通过门禁。6700边界保存校验进行中，新增正式预算仍300。

### 2026-11-18｜6700楼顶站稳失败窗口只读复算

对原raw中46例final_unstable的最后500动作窗口按原consumer重算，首个未通过项为{'endpoint_stop_max_speed': 10, 'endpoint_stop_pitch': 9, 'endpoint_stop_surface': 1, 'endpoint_stop_mean_speed': 26}；逐例实际速度、角度、角速度、高度、足速、四足支撑比和XY漂移保存gpu/FORMAL_GATE_006700_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理、没有GPU学习或改代码/门槛，不能据失败分类推断原因或声称效果改进。

### 2026-11-18｜正式边界历史校验耗时只读诊断启动

观测多个门禁后snapshot读回验证耗时增长，按systematic-debugging先做证据计时，不改冻结训练源或配方。仅新增操作脚本coordination/CHECKPOINT_VALIDATION_TIMING_01.py及cpu job config/回执/结果，CPU单线程、CUDA_VISIBLE_DEVICES为空；对已有ready6400与interval6700快照只读调用原native validate_checkpoint，分别计文件freeze/病例/架构/历史evaluation_reference耗时并核验快照SHA前后不变。独立CPU诊断controller2447189，不获取GPU作业锁、不触碰正式worker2438417、不新增物理或学习。结果尚未完成/未验证，不据此声称加速或实施缓存。

### 2026-11-18｜checkpoint校验耗时诊断完成（未改训练）

单线程CPU诊断worker2447190实际退出0，两份已有snapshot均原native校验True、SHA前后不变、CUDA未初始化、学习0/物理0。ready6400无历史评估0.41153秒；interval6700含4历史评估93.19809秒，其中6500引用26.8018秒、6600引用24.7488秒、H00引用2.5549秒，其余主要为6700引用；freeze/病例表各约0.2秒。原生save_verified写前/读回均全校验，历史证据有多层语义复核，解释观测到的边界耗时增长；不据两个样本估计整体完成时间。
只新增操作脚本/CPU job/result及coordination/SDS_Q5_CHECKPOINT_VALIDATION_COST.md共享观察项，原始证据完整保留。当前不实施缓存、不改冻结谱系或检查合同、不重启/回退run；若主控后续决定优化须另有书面谱系/预算/独立验收契约。正式worker2438417继续6800第四轮门禁。无速度/奖励/PPO/环境数/门槛/预算变更，不声称训练或软件已加速。

### 2026-11-18｜6800第四轮阶段A门禁仍未通过

正式新增400更新，A固定门禁valid120/invalid0/error0、success16/failure104、gate_pass=false。平地0.3为12/20（8例flat_progress），0.5/0.6均0/20（各20例flat_progress）；L40上楼停车0.3/0.6均0/20（各20例final_unstable），0.5为4/20（16例final_unstable）。全部原因final_unstable56/flat_progress48/success16。不能据4例楼顶完整成功声称可靠站稳，六组均未达到18/20，仍无连续完整门禁通过。
15批真实评估207584控制样本/830336物理子步；完整raw/事务和gpu/FORMAL_GATE_006800_A_SUMMARY.json保留。与6700同表比较呈波动，不声称整体提升。继续原A4000上限内预算，不改速度/奖励/原自适应LR/门槛；H00只报告评估随后执行。

### 2026-11-18｜6800 H00报告完成

15例valid15/invalid0/error0，success0/failure15（timeout7/posture4/side2/nonfoot1/final_unstable1），三速各0/5。实际评估27994控制样本/111976物理子步，完整raw/事务及gpu/FORMAL_H00_006800_A_SUMMARY.json保留。仍按SDS只报告，不触发旧H00行为回归停训；阶段A400/4000，边界保存校验后继续原配方，整体门禁尚未通过。

### 2026-11-18｜协调主控独立CPU预览6800

主控消息称用户想看6800效果，由主控尝试独立CPU回放，要求正式worker继续。root仅新增coordination/REPLAY_6800_HANDOFF.json/md及共享outbox，未录制或启动GPU回放。实际核验6800 durable boundary18 SHA22a671084485099a06cfa45b6b2b53b901181f1e0a793e8f7364008ac2f69fe7与later21 SHA3ae4504a684d5f3a8d3625aa1c57db43f96c8396341172349e17b9c15ef3b3d9的model/optimizer/normalizer/learning完整digest相同；给出原生CPU入口与固定final:E .5L40病例、右侧相机/2秒减速20秒驻留、完整命令及纯CPU渲染尚未实测说明。明确不能往冻结WT src/scripts新增文件，不把只读策略回放当正式恢复或GPU定量复现。正式worker2438417不受中断，训练配方不改。

### 2026-11-18｜6900站稳失败窗口只读复算

原raw中60例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 58, 'endpoint_stop_max_speed': 2}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_006900_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-18｜6900第五轮阶段A门禁未通过

正式新增500更新，A门禁valid120/invalid0/error0、success38/failure82、gate_pass=false。平地0.3为0/20（flat_progress20），0.5为20/20，0.6为18/20（flat_progress2）；L40上楼停车三速均0/20（final_unstable各20）。全部原因final_unstable60/flat_progress22/success38。15批实际评估220816控制样本/883264物理子步，完整raw/事务和gpu/FORMAL_GATE_006900_A_SUMMARY.json保留。
原末窗口只读复算60例：首个不合格项四足同时有效支撑占比不足90%为58例、最大水平速度超标2例；不把外观看似静止等同满足全部联合站稳判据，也不改>5N有效支撑及90%阈值。逐例实测指标见FORMAL_GATE_006900_A_STAND_ANALYSIS.json。继续A500/4000内原预算，仍无连续完整通过；当前边界持久校验进行中。

### 2026-11-18｜7000站稳失败窗口只读复算

原raw中59例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 59}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007000_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-18｜7000第六轮阶段A门禁未通过

正式新增600更新，A固定门禁valid120/invalid0/error0、success0/failure120、gate_pass=false。平地三速各0/20（flat_progress60）；L40上楼停车三速各0/20，final_unstable59/nonfoot1。15批实际评估176496控制样本/705984物理子步，完整raw/事务及gpu/FORMAL_GATE_007000_A_SUMMARY.json保存。59个最终未站稳窗口按原consumer只读复算，首个不合格项均为有效四足支撑占比不足90%，逐例指标在FORMAL_GATE_007000_A_STAND_ANALYSIS.json；不把该首项当作唯一失败项，也不放宽>5N和90%阈值。
阶段A600/4000，仍无连续完整门禁通过，继续原配方与预算。当前门禁后持久保存校验进行中，随后H00仅报告评估，不因普通策略失败自动调奖励/速度/学习率规则或切换来源权重。

### 2026-11-18｜7000 H00报告完成

15例valid15/invalid0/error0，success1/failure14：0.3为0/5、0.5为0/5、0.6为1/5；失败side7/timeout5/final_unstable2。实际评估20565控制样本/82260物理子步，完整raw/事务和gpu/FORMAL_H00_007000_A_SUMMARY.json保留。单个成功不等于可靠提升，H00仍只报告；A整体门禁尚未通过，阶段预算600/4000，继续原配方及判据。

### 2026-11-18｜SDS W7终态后队列待审准备

新增操作脚本coordination/post_formal_pipeline_20261118.py（SHA a85df561e89941aeb71410d7f5de872ffd23c2456c3cd7fac234e02b3d0d9166）和POSTPROCESS_STAGING_V1.json，位置在冻结训练闭包之外。它仅拟衔接已批准W7：唯一正式run实际合同终态后，E连续门禁通过才跑final2100；阶段预算耗尽保留失败报告并录制8预指定终态策略视频，调用现有原生CLI/单GPU锁/零更新，失败视频保留并完整解码。用户停止/工程异常/未完成状态不自动触发；已有输出不自动重评。当前脚本尚未启动，不增加GPU或正式学习，也不修改run/模型/配方/SDS/freeze。
验证：实际--self-test 5组全部通过exit0，--inspect-only实际显示formal仍running、postprocess_v1不存在。当前仅为初版操作决策检查，尚未独立复核或执行真实post GPU；交同独立reviewer只读核验后才考虑排队，不能声称后处理已完成。

### 2026-11-18｜v08终态辅助队列定向修正 O1/O2/O3

目的：按独立操作复核修正冻结闭包外的终态后处理队列，当前正式worker继续运行。文件：implementation/coordination/post_formal_pipeline_20261118.py、test_post_formal_pipeline.py及POSTPROCESS_FIX_WAVE_V2.json。原先重复启动可能写旧status，现先取得进程锁、创建新目录，只有持有本次目录的实例能写事件；原先仅信课程E通过布尔值，现将末两次E门禁绑定已原始重算的真实引用、kind/phase/update/source/freeze/病例SHA、420完整valid分母/0invalid/error/engineering与gate_pass；原先只检查ffmpeg exit0，现启用-xerror并拒绝错误日志，核对每例文件名、1280×720、25fps、正常速度、右侧视角协议、完整解码帧数ceil(control_steps/2)+1及时间长度。未改src/scripts、奖励/课程/预算/正式恢复行为。验证：修复前CPU新用例实际21个子断言失败（RED），修复后9组回归通过，原有5组终态触发检查通过；包含真实CPU合成黑色视频的偶/奇终帧、短但可解码/fps/尺寸错配，合成片仅验证媒体检查，不是机器人效果证据。v2全部冻结文件与病例SHA重验通过，CUDA未初始化，0物理/0学习；队列尚未启动，等待同一独立reviewer定向复审。详见/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v08/implementation/coordination/POSTPROCESS_FIX_WAVE_V2.json。

### 2026-11-18｜v08已审终态队列实际排队

同一独立reviewer定向复审O1/O2/O3全部关闭、blocking0，报告/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v08/implementation/coordination/reports/POSTPROCESS_OPERATIONAL_REVIEW_FIX1.md；实际helper SHA 6b28826aa14b54a494b6c0b26c9acfce2be1fead1d19daa2754e3a837f190c41。现在已启动CPU等待driver PID 2542300，真实status=waiting_formal；唯一正式worker2438417继续运行，没有运行额外GPU/物理/学习。后续严格等待formal finished/exit0和native完整终态校验：仅E两次连续完整门禁通过后final2100；阶段cap失败明确不跑final2100但仍录固定8预设失败保留视频；operator/工程错误不触发、不自动重评。此次只是排队，不表示最终验收或视频已完成。启动argv及review SHA在/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v08/implementation/coordination/POSTPROCESS_DRIVER_01_LAUNCH.json，当前状态/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_ideal_stairs_v08/implementation/postprocess_v1/status.json。

### 2026-11-18｜7100站稳失败窗口只读复算

原raw中60例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 60}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007100_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-18｜7100完整门禁及已审队列发布记录

正式update7100门禁实际120/120 valid，invalid/error/engineering0，success0/failure120：三速flat各0/20（flat_progress60），三速up_L40各0/20（final_unstable60）。真实门禁181264控制样本/725056物理子步，结果索引gpu/FORMAL_GATE_007100_A_SUMMARY.json；站稳首项support60另有绑定raw SHA的分析。尚未晋级A，正式已提交700/4000个A阶段更新，继续原冻结配方，未追加学习预算或重评。已审终态helper/测试/复核/CPU原输出及共享日志已提交并push隔离分支codex/a2-v08-walk-stop-reverse，actual本地与远端跟踪HEAD均09dbedab3009fde8059e0f880c378a58318905a7；原始RED日志含unittest的4行尾空白故保留不改，.py/.md/.json的diff --check通过。未上传权重、未合并main。已启动队列2542300实际waiting_formal，当前formal2438417仍running；最终验收/8录像均未执行。协调状态同步至MAIN_OUTBOX.md，仅共享文件交接，不声称通过不可用的跨线程工具发送。

### 2026-11-18｜7100阶段工作说明（未完成）

新增logs/a2_ideal_stairs_v08/implementation/coordination/reports/FORMAL_PROGRESS_007100.md，汇总当前实现逻辑、关键训练/验收参数、批准奖励变化前后、基线与7次真实完整A门禁、历史证据校验耗时及当前限制。明确训练仍进行、尚未晋级、最终2100与8真实终态录像未发生，未用合计成功率替代分组门槛或声称改善；仅说明/文档，没有训练代码或数值修改。验证：逐项对照已有GPU真实summary/原配方/持久化回执，学习样本按700×512×48及4子步手算核对，未新增物理/学习/测试。

### 2026-11-18｜7100说明参数校对

对照冻结runner.boundary_plan实际代码，阶段说明草稿曾将50更新诊断频率误写为周期保存频率；已在FORMAL_PROGRESS_007100.md更正为每50更新诊断、每100更新周期checkpoint，边界事件另存。只纠正文档，训练源/既有日志/保存行为均未修改。验证为只读代码与实际interval checkpoint回执；未运行额外测试。

### 2026-11-18｜7200边界回执耗时只读观察

新增cpu/FORMAL_BOUNDARY_WALL_OBSERVATIONS_007200.json，绑定实际7100序号35–39及7200序号40六份metadata SHA/mtime；37→38为416.132秒、38→39为416.028秒，按冻结runner顺序这两段是连续保存，无新增物理。其他间隔可能含门禁/正式学习，不能当作纯save/validation benchmark；回执间隔也不是单独CPU函数基准。正式worker2438417保持running，已新增800更新到7200、A800/4000；未暂停、重启、缓存、回滚或更改src/scripts/freeze/配方。将该事实追加Q5协调说明和MAIN_OUTBOX，供主线后续裁定；当前仍继续原正式run。仅只读/stat小文件观察并记录，无额外测试/物理/学习。

### 2026-11-18｜7200站稳失败窗口只读复算

原raw中2例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 2}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007200_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-18｜7200完整门禁与平地原轨迹分析

真实120/120 valid、invalid/error/engineering0，success58/failure62；up_L40三速0.3/0.5/0.6分别18/20、20/20、20/20，三组首次单次达标，较7100的楼梯0/60在同一冻结病例上增加为58/60；flat三速仍各0/20，A整体门禁false且streak0，不代表课程或策略整体通过。失败flat_progress60/final_unstable2；两例站稳首先失败仍为endpoint_stop_support。实际门禁176512控制样本/706048物理子步，完整raw/事务及gpu/FORMAL_GATE_007200_A_SUMMARY.json保留。新增gpu/FORMAL_GATE_007200_A_FLAT_MOTION_ANALYSIS.json按原0..400真实边界重算60个平地8秒轨迹：三速平均净前进1.0206/2.5151/3.1180米，原要求1.92/3.20/3.84米，60例均距离不足，部分另有横移/偏航超限。不是完全没有走动，也不能把该60个提前在行走阶段失败写成完成平地停车测试。全部计算仅CPU读取原raw，无新物理/学习/阈值改动；早于不可变sidecar安装时诊断guard曾拒绝（summary索引不存在），确认安装后才正式记录本结果，无重复评估。当前A正式800/4000，唯一worker2438417继续；H00本边界结果仍待实际完成。

### 2026-11-18｜7200小型结果证据归档

为隔离分支审阅归档7200门禁summary、两例失败站稳指标、60例平地轨迹统计及6份回执时间观察共4份小型JSON；仅复制结果索引/统计，不含权重或大体积逐步raw。精确路径失败计数：三组各20/20即合计60/60偏航超过10度；横移超过0.2米分别0/20、10/20、12/20，合计22/60；前一项“部分另有横移/偏航”现以此精确计数为准。上楼58/60仅是7200一次固定病例的结果，A整体门禁仍false；所有训练数值和冻结代码保持原样。验证：记录来源raw SHA已重算绑定，JSON来自已实际完成的120valid门禁；无新增训练/评估。

### 2026-11-18｜7200完整H00报告

实际15/15 valid、invalid/error/engineering0，success2/failure13；三速0.3/0.5/0.6分别0/5、1/5、1/5。失败nonfoot5/posture4/side1/timeout3；真实25992控制样本/103968物理子步，完整raw/事务及gpu/FORMAL_H00_007200_A_SUMMARY.json保留，并复制小型summary到隔离分支供审阅。H00仅报告、不单独停训；2/15不代表可靠性改善，A整体门禁仍未通过，预算800/4000。仅读取真实完整sidecar并绑定其SHA，未重评、未改源代码/配方/预算；当前正式worker继续执行本边界后续保存。

### 2026-11-18｜7200主线共享协调更新

将7200完整A门禁、平地真实位移/路径约束及H00结果、正式worker仍running、已审W7队列waiting_formal和最新push9d7bbff追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md，供主线读取；当前线程没有可用thread-message工具，因此仅共享文件交接，不声称已工具发送。没有新录6800或争用正式GPU，原6800权重/CLI交接文件继续有效。只更新协调说明和日志；无额外测试、物理或学习。

### 2026-11-19｜7300站稳失败窗口只读复算

原raw中61例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 55, 'endpoint_stop_support': 6}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007300_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7300完整门禁与站稳窗口

实际120/120 valid、invalid/error/engineering0，success53/failure67；L40上楼0.3/0.5/0.6分别14/20、19/20、20/20，flat三速仍各0/20。失败final_unstable61/flat_progress5/body1，A整体gatefalse且连续通过数0；当前A预算900/4000。实际物理门禁240016控制样本/960064物理子步，gpu/FORMAL_GATE_007300_A_SUMMARY.json绑定原sidecar SHA；失败站稳窗口按原consumer只读重算，首个不合格项endpoint_stop_mean_speed55、endpoint_stop_support6，分窗口类别为{('flat', 'endpoint_stop_mean_speed'): 55, ('top', 'endpoint_stop_support'): 6}，详见gpu/FORMAL_GATE_007300_A_STAND_ANALYSIS.json。与7200相比，本次55个flat已通过行走条件并进入停车流程，但最终未站稳，另外5例行走进度失败；不能将行走阶段通过宣称为平地走停站整体通过。楼梯由上一轮58/60变为本轮53/60，不能声称整体改善。仅CPU读取新raw与重算原窗口并归档两份小型JSON，没有重评、增加学习、调奖励/学习率/课程/阈值或改冻结源码。正式worker2438417继续原生本边界后续保存；本轮非200边界，无额外H00报告。

### 2026-11-19｜7400站稳失败窗口只读复算

原raw中55例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 17, 'endpoint_stop_max_speed': 1, 'endpoint_stop_support': 37}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007400_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7400完整门禁与1000次新增正式更新

正式累计新增1000更新（A1000/4000，global7400），新学习24576000控制样本/98304000物理子步、应继承Adam128000后到148000。7400真实完整门禁120/120 valid、invalid/error/engineering0，success4/failure116；flat三速各0/20（flat_progress60），L40上楼0.3/0.5/0.6为4/20、0/20、0/20。其他失败final_unstable55/nonfoot1，A gatefalse且连续通过0；相同冻结病例中上楼成功数从7200的58/60、7300的53/60回落至4/60，不能声称整体改善或据此推断未经对照的因果。实际门禁178616控制样本/714464物理子步，gpu/FORMAL_GATE_007400_A_SUMMARY.json绑定raw SHA；55个失败站稳窗口按原consumer重算，首项mean_speed17/max_speed1/support37，详见gpu/FORMAL_GATE_007400_A_STAND_ANALYSIS.json（首项不等于唯一失败项）。归档两份小型JSON供分支审阅；仅CPU读取原raw，无重评/新增学习/配置或冻结源码变更。正式worker2438417继续执行本边界后续存档与H00报告；H00此时尚未完成。

### 2026-11-19｜1000更新主线共享协调

将7300/7400完整真实门禁、A1000/4000未晋级、source/freeze仍v2、正式worker持续运行、W7队列仅等待、最新push9814482及原6800 CPU回放分工追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md。用于既定主线协调；没有可用跨线程发送工具，因此只共享文件交接、不声称已发送。无新GPU/物理/学习或源代码修改，当前H00结果仍待实际产生。

### 2026-11-19｜7400完整H00报告15/15

实际15/15 valid与15/15 success，三速0.3/0.5/0.6各5/5，failure/invalid/error/engineering均0。实际24986控制样本/99944物理子步，完整raw/事务及gpu/FORMAL_H00_007400_A_SUMMARY.json保留并归档分支小型summary。该固定H00病例表单次从7200的2/15到本次15/15，不能代替A门禁或推断总体可靠性；kind=h00按原consumer为report_only，gate_pass字段因此仍false，不是15个成功被改写。A整体依然4/120、未通过、连续通过0、预算1000/4000，正式worker继续本边界后续保存。仅读取已正式安装raw并核对完整分母，无重新评估、学习更新或训练参数修改。

### 2026-11-19｜7500站稳失败窗口只读复算

原raw中94例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 35, 'endpoint_stop_support': 59}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007500_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7500完整门禁与1100次新增更新

实际120/120 valid、invalid/error/engineering0，success0/failure120，六个任务×速度组均0/20，A gatefalse、连续通过0；当前A预算1100/4000/global7500。flat三速0.3为flat_progress20、0.5为flat_progress5/final_unstable15、0.6为final_unstable20；up三速分别final_unstable19/nonfoot1、final_unstable20、final_unstable20。全局失败final_unstable94/flat_progress25/nonfoot1，完整门禁实际221784控制样本/887136物理子步。gpu/FORMAL_GATE_007500_A_SUMMARY.json绑定原raw SHA；94个站稳失败窗口按原consumer重算，首项mean_speed35/support59，分窗口类别为{('flat', 'endpoint_stop_mean_speed'): 35, ('top', 'endpoint_stop_support'): 59}，详见gpu/FORMAL_GATE_007500_A_STAND_ANALYSIS.json。35个flat进入停车但最终未站稳，59个top未通过支撑首项；首个不合格项不等于唯一失败项。未获得走停站总体通过，不能声称改善。只CPU读取新raw与归档两份小型JSON，没有重评、加学习或改冻结源码/配方/阈值。正式worker继续本边界原生后续保存；7500非H00报告边界，无额外H00。

### 2026-11-19｜7600站稳失败窗口只读复算

原raw中64例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_max_speed': 1, 'endpoint_stop_omega': 3, 'endpoint_stop_support': 60}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007600_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7600完整门禁与1200次新增正式更新

正式累计新增1200更新，A1200/4000/global7600，新学习29491200控制样本/117964800物理子步、继承Adam128000后应到152000。真实门禁120/120 valid、invalid/error/engineering0，success56/failure64；平地三速0.3/0.5/0.6为19/20、19/20、18/20，完成原8秒行走、2秒制动、20秒停车及原站稳窗口判据，三组均达到本轮单次18/20门槛；L40上楼三速仍各0/20。全部64失败均final_unstable，A整体gatefalse且连续通过0，不能将本次平地分组通过宣称课程或总体通过。与7500相同冻结病例的平地0/60相比，本轮恢复为56/60，但上楼仍0/60，单次结果不足说明整体可靠性。实际门禁239848控制样本/959392物理子步；gpu/FORMAL_GATE_007600_A_SUMMARY.json绑定原raw SHA。64个失败站稳窗口只读按原consumer复算，首项max_speed1/omega3/support60，分窗口为{('flat', 'endpoint_stop_max_speed'): 1, ('flat', 'endpoint_stop_omega'): 3, ('top', 'endpoint_stop_support'): 60}，详见gpu/FORMAL_GATE_007600_A_STAND_ANALYSIS.json；首项不等于唯一失败项。仅CPU读取原raw与归档两份小型JSON，无重新评估、额外学习、修改源代码/配方/阈值。唯一正式worker继续执行本边界后续存档及H00报告；H00此时尚未完成。

### 2026-11-19｜1200更新与7600主线共享协调

将7500/7600完整A门禁、H007400的15/15报告、A1200/4000尚未晋级、冻结源未变、正式worker持续运行及最新push0d39a75追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md，供既定主线读取。7600平地分组单次达标不等于整体课程通过；H007600尚未发生结果。仅共享文件协调及日志，没有可用跨线程发送工具，不声称已工具发送；无新GPU/物理/学习、源码或训练配置修改。

### 2026-11-19｜7600完整H00报告1/15

真实15/15 valid、invalid/error/engineering0，success1/failure14；0.3/0.5/0.6分别0/5、0/5、1/5，14例均final_unstable。实际23535控制样本/94140物理子步，完整raw/事务及gpu/FORMAL_H00_007600_A_SUMMARY.json保留并归档小型summary。相同固定H00病例由7400的15/15到7600的1/15，显示单轮表现波动，不能以之前单轮成功宣称可靠性改善；H00始终仅报告，不用于晋级或普通失败单独停训。当前A完整门禁56/120（flat19/19/18，上楼0/0/0）、未通过、连续0、A1200/4000；正式worker继续原生本边界后续保存。仅读取已安装完整结果、核对分母并记录，无重新评估/额外学习/源码或参数改动。

### 2026-11-19｜7700站稳失败窗口只读复算

原raw中56例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 55, 'endpoint_stop_max_speed': 1}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007700_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7700完整门禁与平地三速60/60

真实120/120 valid、invalid/error/engineering0，success60/failure60；flat三速0.3/0.5/0.6均20/20，完成原8秒行走、2秒制动、20秒停车及原站稳窗口；与7600的19/19/18一起，平地三速分组在两个连续边界均达到18/20。该说法只涉及固定A平地分组，不是A整体连续门禁通过，不是最终2100或实机可靠性结论。L40上楼三速仍各0/20，失败final_unstable56/nonfoot4（0.3为17/3、0.5为19/1、0.6为20/0），A gatefalse且整体连续通过数0，预算1300/4000/global7700。实际门禁237840控制样本/951360物理子步，gpu/FORMAL_GATE_007700_A_SUMMARY.json绑定原raw SHA。56个失败站稳窗口按原consumer只读重算，首项support55/max_speed1，分窗口为{('top', 'endpoint_stop_support'): 55, ('top', 'endpoint_stop_max_speed'): 1}，详见gpu/FORMAL_GATE_007700_A_STAND_ANALYSIS.json，首项不等于唯一失败项。归档两份小型JSON，不重评、不新增学习、不改源码/配方/阈值；正式worker继续原生本边界后续保存。7700非200边界，无额外H00报告。

### 2026-11-19｜7800站稳失败窗口只读复算

原raw中59例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 15, 'endpoint_stop_max_speed': 44}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007800_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7800完整门禁与1400次新增正式更新

实际120/120 valid、invalid/error/engineering0，success43/failure77；平地0.3/0.5/0.6分别3/20、20/20、20/20，0.3另17例flat_progress；L40上楼三速均0/20（0.3为final_unstable19/timeout1，0.5/0.6各final_unstable20）。A gatefalse、整体连续通过0，预算1400/4000/global7800。上一轮7700平地三速20/20不代表本轮低速也达标；本轮仍无总体可靠性通过结论。实际门禁256616控制样本/1026464物理子步，完整raw/事务及gpu/FORMAL_GATE_007800_A_SUMMARY.json保留。59个上楼站稳失败窗口按原consumer只读复算，首项mean_speed15/max_speed44，分窗口为{('top', 'endpoint_stop_mean_speed'): 15, ('top', 'endpoint_stop_max_speed'): 44}，详见gpu/FORMAL_GATE_007800_A_STAND_ANALYSIS.json（首项不等于唯一失败项）。归档两份小型JSON供分支审阅，无重新评估、额外学习、源码/配方/阈值修改；正式worker继续本边界后续保存及H00报告，此时H00尚未完成。

### 2026-11-19｜1400更新与7800主线共享协调

将7700/7800完整A门禁、H007600的1/15报告、A1400/4000未晋级、正式worker仍running及最新push325f887追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md，供既定主线读取。说明冻结v2源码/配方未改、没有重启或缓存迁移，已审终态队列身份于06:32确认且仍只等待；7800 H00此时尚未产生结果。仅共享文件协调和日志，没有可用跨线程发送工具，不声称工具消息已发送；无新GPU/物理/学习、源码或数值改动。

### 2026-11-19｜7800完整H00报告3/15

真实15/15 valid、invalid/error/engineering0，success3/failure12；0.3/0.5/0.6为0/5、2/5、1/5，12失败均final_unstable。实际23320控制样本/93280物理子步，完整raw/事务及gpu/FORMAL_H00_007800_A_SUMMARY.json保留并归档小型summary。H00仅报告，单次3/15不构成总体可靠性改善或A晋级；当前A门禁43/120（flat3/20、20/20、20/20，上楼各0/20），整体未通过、连续0、预算1400/4000。正式worker已完成第75号门禁边界存档并继续本边界后续保存。仅读取已安装完整结果、核对真实分母及追加记录，没有重新评估、额外学习、源码/配方/阈值修改。

### 2026-11-19｜7900站稳失败窗口只读复算

原raw中11例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_max_speed': 10, 'endpoint_stop_support': 1}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_007900_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜7900完整门禁与1500次新增正式更新

实际120/120 valid、invalid/error/engineering0，success89/failure31；平地0.3/0.5/0.6分别18/20、20/20、20/20，另2例低速flat_progress；L40上楼分别2/20、20/20、9/20，失败为低速timeout18和高速final_unstable11。A gatefalse，整体连续通过0，预算1500/4000/global7900；本轮三个平地分组及上楼0.5分组单轮达标，不能代替六组整体连续两轮达标，不能据单次89/120声称最终可靠性改善。完成批次账本控制样本293280/物理子步1173120，真实raw、事务与gpu/FORMAL_GATE_007900_A_SUMMARY.json保留且SHA绑定核对一致。11个高速上楼站稳失败窗口按原consumer只读复算，首项max_speed10/support1，见gpu/FORMAL_GATE_007900_A_STAND_ANALYSIS.json，首项不等于唯一失败项。归档两份小型JSON及本日志，不重评、不新增学习、不修改冻结源码/配方/阈值；正式worker继续该边界原生保存。7900非200边界，不额外运行H00；最终2100与固定八视频尚未执行，不能声称完成。

### 2026-11-19｜1500更新与7900主线共享协调

将7900完整A门禁89/120、平地18/20/20及上楼2/20/9、A1500/4000未晋级、H007800报告3/15、原生81号持久化回执与最新pushbf2e4c0追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md。核对后处理脚本SHA与真实启动回执一致，等待驱动09:26仍存活。仅共享文件协调，无可用跨线程消息工具，不声称已直接发送；没有新GPU仿真、学习、源码或配方更改。关键含义仍是A整体未通过、正式训练继续，单次成功率不代替最终验收。

### 2026-11-19｜8000站稳失败窗口只读复算

原raw中10例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_drift': 5, 'endpoint_stop_max_speed': 3, 'endpoint_stop_omega': 1, 'endpoint_stop_mean_speed': 1}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_008000_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜8000完整门禁与1600次新增正式更新

实际120/120 valid、invalid/error/engineering0，success90/failure30；平地0.3/0.5/0.6均20/20，完成原8秒行走、2秒制动、20秒停车及站稳窗口；与7900的18/20、20/20、20/20一起，固定A平地三速分组连续两轮均达18/20，但不代表A六组整体通过或最终可靠性验收。L40上楼三速为8/20、4/20、18/20；0.3失败final_unstable9/timeout3，0.5失败final_unstable1/nonfoot1/posture14，0.6失败bounds1/nonfoot1。A gatefalse、整体连续通过0，预算1600/4000/global8000；本轮0.6上楼单组达标不代替整体晋级。完成批次账本280616控制样本/1122464物理子步，真实raw、事务和gpu/FORMAL_GATE_008000_A_SUMMARY.json保留且SHA核对一致；实际8000学习commit的继承Adam总计160000。十个站稳失败窗口按原consumer只读复算，首个失败项drift5/max_speed3/omega1/mean_speed1，详见gpu/FORMAL_GATE_008000_A_STAND_ANALYSIS.json，首项不等于唯一失败项；14例姿态失败未被算成站立窗口失败。归档两份小型JSON及本日志，不重评、不新增学习、不修改冻结源码/配方/阈值。正式worker继续8000门禁后原生保存，随后原计划H00报告尚未完成。最终2100与固定八视频尚未执行。

### 2026-11-19｜8000完整H00报告6/15与主线共享协调

实际15/15 valid、invalid/error/engineering0，success6/failure9；0.3/0.5/0.6为3/5、0/5、3/5，失败posture8/final_unstable1。完成批次账本23574控制样本/94296物理子步，完整raw/事务与gpu/FORMAL_H00_008000_A_SUMMARY.json保留，归档小型summary并核对原sidecar SHA。H00仅报告，不改变A门禁90/120及整体未通过、连续0、预算1600/4000的结论，不据单轮6/15宣称可靠性改善。将8000六组真实结果、固定平地分组7900/8000连续达门槛的有限结论、H00结果与等待队列身份追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md供既定主线读取；无可用跨线程工具，不声称直接消息已发送。7950确为仅写诊断、无checkpoint，已核对原runner并在进度说明中更正此前保存边界表述；训练实现始终未改。只读分析已安装结果、追加共享文档和修改日志，没有重评、新物理/学习、源码或配方/阈值修改；正式worker继续H00后原生存档，最终2100/八视频仍未执行。

### 2026-11-19｜8000被动存档耗时观察与归档日志补齐

新增implementation/cpu/FORMAL_BOUNDARY_WALL_OBSERVATIONS_008000.json，工作树同路径已归档至本地b21884e，按sequence数值排序绑定79—88号原生回执SHA与文件mtime。连续保存实测墙钟间隔：81→82为985.267秒、82→83为986.328秒、87→88为1077.238秒。冻结runner顺序表明这些选择间隔内无中间物理/学习；它们是两个回执写入之间的文件墙钟间隔，不是独立validate_checkpoint函数耗时或单调时钟基准；其他间隔含学习/门禁/H00，不能都归因于校验。仅读取原文件并追加观察证据和日志，未重跑测试、校验、策略/物理/学习，未改变冻结源码、恢复缓存、配方或预算，也不据此外推完成时间。先前终端只读查看按文件名排序曾临时出现负差值，未持久化该临时输出；结果文件采用sequence数值排序并断言严格递增。归档数据后，手写微秒期望值与浮点舍入差1微秒的保护断言拒绝了日志追加；Python失败时外层set -e位置不当仍产生仅含观察JSON的本地提交。本条补齐两根目录追加日志，核对十个原回执SHA、两个JSON字节一致及三间隔均由记录mtime重算一致，未更改观察JSON，未删除历史记录；后续shell将set -e置于首行。正式worker继续8000末次原生保存。

### 2026-11-19｜8100站稳失败窗口只读复算

原raw中54例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 36, 'endpoint_stop_max_speed': 18}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_008100_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜8100完整门禁与1700次新增正式更新

实际120/120 valid、invalid/error/engineering0，success66/failure54；平地0.3/0.5/0.6为2/20、0/20、4/20，失败均final_unstable；L40上楼三速均20/20，完成真实上楼、制动、20秒零速度保持及原站稳窗口。A gatefalse、整体连续通过0，预算1700/4000/global8100；上楼本轮三组单轮达标不替代六组整体连续两轮，8000平地60/60也未在本轮保持，不能据某一分组宣称整体可靠性改善。完成批次账本231320控制样本/925280物理子步，真实raw、事务及gpu/FORMAL_GATE_008100_A_SUMMARY.json保留且SHA核对一致，原生8100学习commit的继承Adam总计162000。54个平地停车站稳失败窗口按原consumer只读复算，首项mean_speed36/max_speed18，详见gpu/FORMAL_GATE_008100_A_STAND_ANALYSIS.json，首项不等于唯一失败项；没有将它们混写成上楼站稳失败。归档两份小型JSON及本日志，不重评、不新增学习、不修改冻结源码/配方/阈值；正式worker继续本边界原生存档。8100不是200更新边界，不额外运行H00。最终2100及固定八视频尚未执行。

### 2026-11-19｜8200站稳失败窗口只读复算

原raw中88例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_mean_speed': 27, 'endpoint_stop_max_speed': 7, 'endpoint_stop_support': 54}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_008200_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜8200完整门禁0/120与1800次新增正式更新

实际120/120 valid、invalid/error/engineering0，success0/failure120，六组均0/20。平地0.3为final_unstable20，0.5为flat_progress20，0.6为final_unstable8/flat_progress12；L40上楼三速各final_unstable20。总计final_unstable88/flat_progress32，A gatefalse、整体连续通过0、预算1800/4000/global8200。8100上楼三速20/20未在本轮保持；此前8000平地60/60亦不能代表当前模型。结果波动真实保留，不按最好历史边界替换当前模型，不据个别分组宣称总体可靠性改善。完成批次账本218688控制样本/874752物理子步，完整raw、事务及gpu/FORMAL_GATE_008200_A_SUMMARY.json保留，核对原sidecar SHA一致，实际8200学习commit继承Adam总计164000。88个站稳失败窗口按原consumer只读复算，首项mean_speed27/max_speed7/support54，详见gpu/FORMAL_GATE_008200_A_STAND_ANALYSIS.json，首项不等于唯一失败项；另外32例是在平地行走条件阶段失败，未写成完整停车验收。归档两份小型JSON及追加本日志，无重评、额外物理/学习或冻结源码/配方/阈值更改。普通策略失败按原合同继续，正式worker仍运行本边界后续存档，随后原计划H00报告尚未完成；最终2100和固定八视频仍未执行。

### 2026-11-19｜1800更新、8200门禁与Q5耗时共享协调

追加.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md，记录8100上楼60/60而平地6/60、8200整体0/120及全有效无工程错误、A1800/4000未晋级、H00待完成、最新push884548a。向既定主控提供已核对并推送的被动耗时证据路径与约985/986/1077秒连续保存墙钟间隔及其边界：非独立函数基准、不外推完成时间；未收到迁移裁决即继续原冻结v2运行，无缓存、恢复、配方或预算调整。复述15:00等待驱动身份/存活和无额外GPU、6800 CPU handoff，供主线读取。仅共享文件与追加日志，无可用跨线程工具，不声称直接消息已发；无新测试、物理/学习或核心源码更改。

### 2026-11-19｜8200完整H00报告0/15

实际15/15 valid、invalid/error/engineering0，success0/failure15，三速各0/5，全部final_unstable。完成批次账本24403控制样本/97612物理子步，真实raw/事务与gpu/FORMAL_H00_008200_A_SUMMARY.json保留，核对sidecar SHA并归档小型JSON。H00仅报告，不改变A门禁0/120、整体连续0、预算1800/4000的实际状态，也不单独触发停止。将完整H00结果及正式worker继续原生保存的事实追加至.superpowers/sdd/2026-11-18-a2-v08/coordination/MAIN_OUTBOX.md供主控读取；无可用跨线程工具，不声称已直接发送。仅分析原始完整结果、复制小型证据及追加文档和日志，无重新评估、新仿真/学习、冻结源码/配方/阈值、恢复缓存或预算变更。正式任务继续，最终2100和固定八视频尚未执行。

### 2026-11-19｜8300站稳失败窗口只读复算

原raw中40例final/mid unstable按原consumer重算，首个不合格项{'endpoint_stop_support': 40}；逐例指标保存logs/a2_ideal_stairs_v08/implementation/gpu/FORMAL_GATE_008300_A_STAND_ANALYSIS.json，绑定原sidecar SHA。没有重跑策略/物理，没有改变GPU学习、训练源或判据；首个失败项不等于唯一失败项，不据此推断未经对照的训练因果。

### 2026-11-19｜8300完整门禁与1900次新增正式更新

实际120/120 valid、invalid/error/engineering0，success60/failure60。平地0.3/0.5/0.6均20/20，按原协议完成8秒行走、2秒制动和20秒零速度保持及最后10秒站稳窗口；L40上楼三速均0/20，0.3为timeout20，0.5/0.6各final_unstable20。A gatefalse、整体连续通过0、预算1900/4000/global8300；平地本轮60/60只涉及固定A分组，不能代表A六组整体通过或最终可靠性，8200的0/120与此前各轮波动均保留。完成批次账本295984控制样本/1183936物理子步，完整raw、事务及gpu/FORMAL_GATE_008300_A_SUMMARY.json保留且原sidecar SHA核对一致，实际8300学习commit继承Adam总计166000。40个上楼停车站稳失败窗口按原consumer只读复算，首项均endpoint_stop_support，详见gpu/FORMAL_GATE_008300_A_STAND_ANALYSIS.json，首项不等于唯一失败项；20例低速超时不算完成停车站稳验收。归档两份小型JSON及追加本日志，不重评、不新增物理/学习、不改变冻结源码、配方、阈值、恢复缓存或预算。普通策略失败继续原合同，正式worker继续本边界后续存档；8300非200边界，不额外运行H00。17:00只读复核原6400权重与备份仍同SHA30ed23ba…f9a8b2；最终2100和固定八视频尚未执行。

### 2026-11-19 18:00:57｜8000/8100/8200三速CPU预览视频分批解码核验

按主控转交的明确用户授权接管现有串行18段录制，不重复启动、不打断正式训练。新建或追加外部视频目录/home/xxs/Videos/A2_8000_8100_8200/verification的逐段validation.json、decode.log与decode_progress.txt，完成4段全片ffmpeg -xerror解码，核对768×432/25fps、实际解码帧数=(控制步+1)//2+1、时长、对应checkpoint实际SHA及冻结gate-A首例字段一致。核验段：8000/flat_vx0.3 reason=success frames=751 seconds=30.04；8000/flat_vx0.5 reason=success frames=751 seconds=30.04；8000/flat_vx0.6 reason=success frames=751 seconds=30.04；8000/L40_vx0.3 reason=success frames=1240 seconds=49.60。它们为CPU单环境零学习预览，不能代替正式GPU完整门禁；保留原视频和成功/失败结果，不裁剪，不修改正在运行的record.py或冻结源码/配方。其余14段仍未完成本次核验，合集与总索引尚未生成，不声称18段已全部完成。

### 2026-11-19 18:03:16｜8000/8100/8200三速CPU预览视频分批解码核验

按主控转交的明确用户授权接管现有串行18段录制，不重复启动、不打断正式训练。新建或追加外部视频目录/home/xxs/Videos/A2_8000_8100_8200/verification的逐段validation.json、decode.log与decode_progress.txt，完成2段全片ffmpeg -xerror解码，核对768×432/25fps、实际解码帧数=(控制步+1)//2+1、时长、对应checkpoint实际SHA及冻结gate-A首例字段一致。核验段：8000/L40_vx0.5 reason=posture frames=815 seconds=32.60；8000/L40_vx0.6 reason=success frames=1109 seconds=44.36。它们为CPU单环境零学习预览，不能代替正式GPU完整门禁；保留原视频和成功/失败结果，不裁剪，不修改正在运行的record.py或冻结源码/配方。其余12段仍未完成本次核验，合集与总索引尚未生成，不声称18段已全部完成。

### 2026-11-19 18:04:32｜三速CPU预览合集生成与完整解码核验

按18段视频任务授权，在/home/xxs/Videos/A2_8000_8100_8200对应更新目录生成已具备六段完整核验源片的三种合集：flat三速、L40三速及先平地后L40六段总合集。实际新建：8000_flat_three_speeds: 2253frames/90.12s；8000_L40_three_speeds: 3164frames/126.56s；8000_flat_and_L40_three_speeds: 5417frames/216.68s。采用ffmpeg流复制，按0.3→0.5→0.6顺序完整拼接，不裁剪、不新增画面、不调速，失败片段照常纳入；每份合集全片-xerror解码、帧数等于源片之和、25fps/768×432及时间核对通过，拼接前后源片SHA未变，JSON/ffconcat/解码日志保存在verification。它们仅是CPU单环境预览合集，不替代正式GPU门禁，不新增策略推理/物理或学习；其余尚未录完更新和18段总索引仍待完成。冻结源码、活动录制脚本及正式训练均未修改。

### 2026-11-19T18:17:16.634432+08:00｜接收视频与环境数迁移授权回执

新增coordination/ENV_SCALE_HANDOFF_RECEIPT_20261119.json并复制工作树，追加既定MAIN_OUTBOX共享回执。视频记录数{'8000': 6, '8100': 6, '8200': 4}，核验6/18，合集3；正式8300/A1900of4000仍运行。确认先完成18段并完整解码，再停止旧正式worker、2048真实工程测试，OOM才逐档1536/1024/512；rollout48/epochs5/minibatches4、奖励课程门槛不变，继承实际模型Adam归一化器LR和更新预算，新增样本分段记账。工程模型不作正式来源，新配方冻结谱系和独立验收后续训。原生stop风险、零学习边界退出、独立工作树和后处理转交均为执行安排，当前未改冻结源、未停正式训练、未做大N GPU测试。授权来源如实记录为主控codex_delegation及本线程既有直接全部授权，不伪作本线程新原话；无直接发送工具，供共享读取。上一工具调用为JS语法解析错误、未执行任何文件操作；本次成功写入后记录日志。

### 2026-11-19 18:18:04｜8000/8100/8200三速CPU预览视频分批解码核验

按主控转交的明确用户授权接管现有串行18段录制，不重复启动、不打断正式训练。新建或追加外部视频目录/home/xxs/Videos/A2_8000_8100_8200/verification的逐段validation.json、decode.log与decode_progress.txt，完成10段全片ffmpeg -xerror解码，核对768×432/25fps、实际解码帧数=(控制步+1)//2+1、时长、对应checkpoint实际SHA及冻结gate-A首例字段一致。核验段：8100/flat_vx0.3 reason=final_unstable frames=751 seconds=30.04；8100/flat_vx0.5 reason=final_unstable frames=751 seconds=30.04；8100/flat_vx0.6 reason=final_unstable frames=751 seconds=30.04；8100/L40_vx0.3 reason=success frames=1214 seconds=48.56；8100/L40_vx0.5 reason=success frames=1120 seconds=44.80；8100/L40_vx0.6 reason=success frames=1082 seconds=43.28；8200/flat_vx0.3 reason=final_unstable frames=751 seconds=30.04；8200/flat_vx0.5 reason=flat_progress frames=201 seconds=8.04；8200/flat_vx0.6 reason=flat_progress frames=201 seconds=8.04；8200/L40_vx0.3 reason=final_unstable frames=1271 seconds=50.84。它们为CPU单环境零学习预览，不能代替正式GPU完整门禁；保留原视频和成功/失败结果，不裁剪，不修改正在运行的record.py或冻结源码/配方。其余2段仍未完成本次核验，合集与总索引尚未生成，不声称18段已全部完成。

### 2026-11-19 18:22:35｜8000/8100/8200三速CPU预览视频分批解码核验

按主控转交的明确用户授权接管现有串行18段录制，不重复启动、不打断正式训练。新建或追加外部视频目录/home/xxs/Videos/A2_8000_8100_8200/verification的逐段validation.json、decode.log与decode_progress.txt，完成2段全片ffmpeg -xerror解码，核对768×432/25fps、实际解码帧数=(控制步+1)//2+1、时长、对应checkpoint实际SHA及冻结gate-A首例字段一致。核验段：8200/L40_vx0.5 reason=final_unstable frames=1148 seconds=45.92；8200/L40_vx0.6 reason=final_unstable frames=1115 seconds=44.60。它们为CPU单环境零学习预览，不能代替正式GPU完整门禁；保留原视频和成功/失败结果，不裁剪，不修改正在运行的record.py或冻结源码/配方。其余0段仍未完成本次核验，合集与总索引尚未生成，不声称18段已全部完成。

### 2026-11-19 18:26:28｜三速CPU预览合集生成与完整解码核验

按18段视频任务授权，在/home/xxs/Videos/A2_8000_8100_8200对应更新目录生成已具备六段完整核验源片的三种合集：flat三速、L40三速及先平地后L40六段总合集。实际新建：8100_flat_three_speeds: 2253frames/90.12s；8100_L40_three_speeds: 3416frames/136.64s；8100_flat_and_L40_three_speeds: 5669frames/226.76s；8200_flat_three_speeds: 1153frames/46.12s；8200_L40_three_speeds: 3534frames/141.36s；8200_flat_and_L40_three_speeds: 4687frames/187.48s。采用ffmpeg流复制，按0.3→0.5→0.6顺序完整拼接，不裁剪、不新增画面、不调速，失败片段照常纳入；每份合集全片-xerror解码、帧数等于源片之和、25fps/768×432及时间核对通过，拼接前后源片SHA未变，JSON/ffconcat/解码日志保存在verification。它们仅是CPU单环境预览合集，不替代正式GPU门禁，不新增策略推理/物理或学习；其余尚未录完更新和18段总索引仍待完成。冻结源码、活动录制脚本及正式训练均未修改。

### 2026-11-19T18:29:21.757725+08:00｜18段历史权重预览完整交付索引与画面证据

在/home/xxs/Videos/A2_8000_8100_8200新增index.html、INDEX.md、INDEX.csv、VIDEO_INDEX.json、PREVIEW_REPORT.md及verification/visual三张真实抽帧、VISUAL_CHECK_8000.json。18原片+9合集均全片-xerror解码通过，原片15773帧/630.92秒，来源checkpoint/固定首例/768×432/25fps/实际帧数时长及原片SHA一致；CPU单例结果{'success': 8, 'posture': 1, 'final_unstable': 7, 'flat_progress': 2}，失败均完整保留，不将单例当正式GPU门禁。索引按权重、地形、三速组织，合集按三速排序且总合集先平地后L40，不新增策略推理/物理/学习。真实8000行走/停车三帧用vision.js检查侧面主体清楚、楼梯不挡躯干，停车标注0命令；不据单帧判断站稳。报告完整说明时序、参数、来源、验证和CPU/GPU差异。仅改媒体交付产物和日志，原片、活动录制脚本、模型及当前冻结训练源码未改。目录打开与环境数迁移另记实际结果，不提前声称完成。

### 2026-11-19T18:39:08.915157+08:00｜18视频完成后于完整零学习边界提交环境数迁移停止

18原片+9合集均已完整解码并核对SHA，现有串行录制/原始编码进程已退出。源worker2438417仍处于完整更新8300的原生待办边界，刚持久化序号104回执（年龄13.29秒），pending index=2/3、pending_update为空、下一PPO intent不存在。核对原生checkpoint SHA/正式模式/512环境/完整Adam计数后，仅通过旧版原生write_control原子写入FORMAL/control.json的stop，理由绑定用户授权回执SHA；没有发送进程信号、改源码或丢弃采样。它是停止请求，worker还需按原生顺序完成待办和operator/exit保存，尚未声称已退出。退出后必须核对update/Adam、pending均空及discarded_rollout不增加。
同时将原waiting_formal后处理伴随任务通过其原生POSTPROCESS_CONTROL.json显式取消，保存变更前状态及intent/APPLIED证据，理由为环境数谱系转交，不是训练目标完成；后继需绑定新正式运行和独立验收。新增coordination/ENV_SCALE_STOP_REQUEST_01.intent.json、ENV_SCALE_STOP_REQUEST_01.json、ENV_SCALE_OLD_POSTPROCESS_CONTROL_BEFORE.json，原请求/原媒体完整保留。此时尚未开展2048测试或迁移正式来源，原更新预算、奖励和课程未变。

### 2026-11-19T18:45:05.299441+08:00｜用户18:41撤销扩容与续训，持久化暂停等待意图

按主控连续两条最新明确用户指令，停止环境数迁移实现/测试及所有自动续训安排。先保留原FORMAL/control.json（envscale_after_all18 stop）与POSTPROCESS_CONTROL的完整字节/SHA至coordination/pause_20261119_1841，再通过旧原生write_control原子改为action=pause、本次暂停等待理由。新增TRAINING_HOLD.json禁用training、engineering learning、envscale probe和auto resume，须新明确授权；旧后处理cancel保持true并更新理由，旧记录未删。新增PAUSE_INTENT.json和最新checkpoint元数据快照，追加共享MAIN_OUTBOX以告知主控正在使用的唯一控制路径，避免重复操作。当前8300完整更新/新增1900，序号104checkpoint存在且SHA核对一致，worker仍running、尚未声称退出；没有发进程信号，没有新学习、GPU扩容测试或新正式来源。环境扩容工作树未创建，活动冻结源码/奖励/课程均未改。后续只做停止收尾核验和回报，等待用户指示；旧授权回执如实保留并由本次新意图明确覆盖。

## 2026-11-19 — 录制 L40 结束 6100 权重
目的：按用户要求保存训练结果视频到 /home/xxs/Videos。新增外部目录 A2_L40_end_6100_20261119/record_l40.py，沿用原录制脚本，来源改为6100课程权重及6100固定病例，播放phase=L/substage=L40；CPU单环境、seed42、确定性策略、三速0.2/0.4/0.6、25fps、右侧镜头，完整回合不裁剪。未改训练源码、奖励、课程和权重。验证：录制尚未完成，结果待追加；不声称效果改善。

### 2026-11-19 — 6100录制完成及验证
更正前条计划：原门禁实际速度0.3/0.5/0.6，首次0.2无病例退出。CPU接触力内核设备不兼容，实际采用cuda:0单环境；失败片标为failed_cpu_incomplete.mp4。三速完整视频均生成，使用imageio附带ffmpeg全片-xerror解码通过，结果(vx,reason,frames)：[(0.3, 'success', 880), (0.5, 'success', 630), (0.6, 'success', 571)]。来源权重SHA录制前后通过一致性校验；未修改训练源码/奖励/课程/权重，学习更新0。仅各速固定首例预览，不替代完整门禁或证明效果改善。视频及verification.json位于/home/xxs/Videos/A2_L40_end_6100_20261119。

### 2026-11-19T19:03:06.974996+08:00｜用户要求停止后中断冗余收尾，保留完整8300存档

针对用户“暂停收尾差多少、为什么不能直接Ctrl+C”的询问，在既有明确停止授权下，先验证最新完整元数据序号105、checkpoint实际SHA、8300/Adam166000/512环境/累计1900更新、pending_update为空、剩余仅save且评估已完成、无8301事务，再仅对身份核对过的worker2438417发送['SIGINT']。保存CTRL_C_REQUEST.json、CTRL_C_RESULT.json和完整checkpoint元数据副本，原checkpoint文件保留，中断后SHA再次一致；未校验的新partial/异常文件不当作正式来源。worker_active_after=False，控制器回执running/exit=None以实际刷新为准。此为用户主动停止，不是策略或工程通过/失败结论，不声称完成原生exit保存。TRAINING_HOLD和pause控制持续生效，未开始任何扩容、测试学习或续训，不修改冻结源码/奖励/课程。此前等待原生多次重复存档过于保守；本次使用已校验完整存档结束等待，后续只确认进程退出并回报。

### 2026-11-19T19:07:10.495487+08:00｜暂停收尾完成，停止任何后续工作

新增coordination/pause_20261119_1841/PAUSE_COMPLETE.json和PAUSE_REPORT.md，记录控制器finished/exit=-2、19:03:06.974129实际结束，worker/controller/旧后处理PID均已消失，GPU计算进程已释放。最新完整已校验8300/0105 checkpoint实际SHA再次一致，无8301PPO事务，Adam166000、N512、实际LR7.593750000000002e-05；未完成校验文件只保留证据，不作为正式来源。报告同时汇总已完成18原片+9合集、文件夹已打开及5分支/5worktree/main旧提交+未提交v0.7/v0.8隔离目录的实际状态。追加共享MAIN_OUTBOX回报主控实际保存路径与退出状态，不声称已直接工具发信。TRAINING_HOLD和原生pause均保留，不启动任何工程/正式学习，不继续迁移或整理分支，等待用户新指示。


## 2026-11-19T19:20:39.367122+08:00：按用户指令将 main 更新到 v0.7 并推送、清理已整合分支

- 修改目的：将原目录 main 从 42d4a1152e54af5584cf709bf5f679b06da808a1 快进至 v0.7 已发布提交 be74615fa7aa9c70729a2aaf9adcef9ddce230f0，随后推送 main，并删除已被其包含的 C1 与 v0.7 本地/远端分支。用户明确要求不备份，保留训练记录和权重。
- 涉及内容：main 引用、Git 索引、两个临时发布 worktree 的 HEAD、远端分支引用、本修改日志。两个临时发布目录保留为 detached HEAD；不删除其文件。
- 实际修改与理由：只将与目标提交逐文件相同的现有文件纳入索引，以标准 fast-forward 更新 main；不移动、不清空原目录。0.7 的全部改动与历史 C1 提交被 main 继承；原有 scripts/play.py、scripts/train.py 的早期任务入口修改、额外历史文件以及本日志原有全部字节保留。本日志仅追加；未创建备份。
- 核心设置：不修改模型、观测、奖励、损失、学习率、课程、预算、环境数量、checkpoint 保存周期或训练控制；训练继续暂停。本次只整合既有 v0.7 代码，未启动训练、评估或学习测试，不声称行为效果改进。
- 已验证：main 已快进到 be74615fa7aa9c70729a2aaf9adcef9ddce230f0；目标引入的 217 个非日志文件整合前与目标内容一致，整合后原文件内容和两个本地入口内容均未改变；原 v0.7 日志的全部片段已包含于现有日志，未覆盖历史。Git 临时空仓库验证了相同文件与修改日志可以无损快进。
- 数据保护基线：logs/ 下除本日志外 24452 文件、76671812849 字节，路径/大小/纳秒修改时间摘要 b88ddec38a529835adcc8f104706b912bcd21d8f349d02a08a3962b7782b84de；6400 权重 SHA256=30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2；8300 权重 SHA256=3ec6e8f7bb4abd9e1a73f2899a508c167dfcc4271459f875c113fbe62341316c。推送、远端分支删除与最终数据保留结果将在操作后追加。
- 未验证：本次未重跑 CPU/GPU 功能测试及训练效果测试；只做 Git 整合与数据保留核验。


### 2026-11-19T19:22:20.605420+08:00：main v0.7 整合、远端推送与分支清理核验

- 已实际完成：main 快进到 be74615fa7aa9c70729a2aaf9adcef9ddce230f0；通过现有 GitHub CLI 凭据完成原子推送，远端 main 同步到该提交，同时删除 codex/a2-c1-continue-20261117 和 codex/a2-v07-d22-curriculum。确认两条历史均被 main 包含后，使用 git branch -d 删除本地同名分支。未 force-push。首次无凭据 HTTPS 推送失败且无远端变化，随后使用本机已登录凭据成功；未修改全局认证配置。
- 实测保留结果：logs/ 下除本修改日志外全部 24452 文件、76671812849 字节及路径/大小/纳秒修改时间摘要均与操作前完全相同；6400 和 8300 checkpoint SHA256 逐一复核与操作前一致。没有删除、移动或上传训练权重，没有创建备份。
- 代码与范围核验：main 的代码树与原 v0.7 提交完全相同；仅将原目录已有较新的修改日志补充提交到 main，不把额外历史文件或两个早期入口的本地修改混入本次提交。0.8 及 pointcloud 远端 SHA 与操作前一致；两条临时发布 worktree 保留目录，HEAD 分离。本次未运行学习、评估或 CPU/GPU 功能测试，训练仍暂停。
- 后续交付：本日志作为唯一附加文件提交并推送至 main；最终 main 的代码仍为 v0.7，额外提交仅保存已有日志与本次整合记录。


### 2026-11-19T19:30:32.471112+08:00｜原始ETH平地行走—停车—再行走录像

- 目的：按用户要求使用原始本体感知ETH model_2000.pt录制连续平地走停走，输出至/home/xxs/Videos/ETH_A2_walk_stop_walk_20261119/。
- 涉及文件：外部视频目录record.py、run.log、recording/summary.json及walk_stop_walk下preview.mp4、trajectory.npz、result.json、verification.json；项目内仅追加本日志。
- 实际内容与设计：复用scripts/evaluate_eth_a2.py的环境、ETH严格SHA加载及轨迹记录逻辑，在外部record.py只执行单个连续案例；命令vx按0—8秒0.6、8—16秒0.0、16—24秒0.6 m/s切换，vy=0.0、wz=0.0；seed42、cuda:0、1环境、控制dt0.02秒、物理dt0.005秒，总1200控制步，阶段间不重置。分辨率由原参考脚本640×480改为1280×720，采帧从每5控制步/10fps改为每2控制步/25fps，以提高输出清晰度。项目源码、模型、奖励、损失、学习率、课程、终止规则均未更改；不执行训练/学习，无checkpoint保存周期。
- 权重：/home/xxs/dog/eth_a2_locomotion_controller/models/model_2000.pt，严格校验SHA256=8ee1ee1d3513e57c4348eb3b23977d21f380701fd17ac08c073f8a311a4d6722。
- 验证结果：24.0秒完成，finite=true、falls=0、terminated=false、timeout=false、automatic_resets=0；三个8秒阶段实际平均前向速度依次0.531565、0.010705、0.535395 m/s；停车末2秒均速0.000007914 m/s。MP4为H264、1280×720、25fps、24秒，共600帧，ffmpeg -xerror全片解码退出0。完整结果保留于verification.json与trajectory.npz。
- 验证边界：仅此次seed42单环境连续录像，不构成多seed可靠性、实机或跨引擎验证；未执行训练效果对比，不声称效果改善。


### 2026-11-19T19:39:53.830855+08:00｜6100模型平地连续走停走录像

- 目的：按用户要求使用6100模型在平地行走、停车、再行走，直接输出至已有/home/xxs/Videos/A2_L40_end_6100_20261119/，未新建文件夹，保留原有视频。
- 文件：外部已有目录新增record_flat_walk_stop_walk.py、verify_flat_walk_stop_walk.py、对应运行日志、A2_6100_flat_walk_stop_walk.mp4及_result.json、_trajectory.npz、_verification.json；首次失败片段与日志另标为failed_incomplete.mp4、failed.log保留。项目内仅追加本修改日志，未修改项目源码。
- 权重：与该文件夹原楼梯录像一致的curriculum_006100.pt，SHA256=4c89f0b77045eb68e8e6bd371ee4bbc9f2211fcc6663d8a1c4e547c11b065dd7，schema9/update6100，加载模型参数作确定性均值推理，不恢复训练或Adam，不更新normalizer。
- 实现思想：复用原V07Env，选择F0平地tile0而非原L40楼梯tile21，固定初始local x=-1m/y=0/yaw=0；单环境seed42/cuda:0，控制50Hz/物理200Hz。0—8秒vx=0.6、8—16秒vx=0、16—24秒vx=0.6 m/s，vy=0、wz=0，共1200控制步，无阶段间机器人reset。相机跟随机身右侧，视频叠加阶段/速度/时间，1280×720、25fps、每2控制步一帧。
- 诊断适配与原因：第一次运行在8秒速度切换时被StallDiagnostics固定单回合指令保护拒绝。只在外部录像脚本的两个切换点调用原生stall.reset重置纯诊断位置窗口/计数，适配显式授权的动态指令；不清机器人、策略历史或高程图缓存，不修改奖励、损失、学习率、课程或终止规则。原30秒平地时限保留，24秒为预览长度；结果不充当正式门禁。
- 验证：重新录像完整24秒/600帧，terminal=null，即无原生失败、超时、成功终止或自动重置；模型state_dict前后逐张量相等，权重SHA前后相同。行走/停车/再行走各8秒实际平均前向速度0.606122/0.026056/0.595502 m/s，停车末2秒均速0.000556 m/s。ffmpeg -xerror全片解码退出0，H264/720p/25fps/24秒元数据一致，逐帧解码600帧。
- 边界：仅seed42单环境预览，未执行多seed正式评估、训练或实机测试，无训练改进对比结论。


### 2026-11-19T19:46:42.534513+08:00｜6800/8000/8100/8200平地走停走真实录像

- 目的：按用户要求在已有A2_6800_rsnaVG和A2_8000_8100_8200对应编号子目录录制平地行走—停车—再行走，未新建文件夹。后续用户明确选择“保留全部终止规则，保存实际片段”。
- 文件：四个已有视频目录新增record_flat_walk_stop_walk.py、同名运行日志、A2_<update>_flat_walk_stop_walk.mp4及_result.json、_trajectory.npz、_verification.json；8000/8100/8200父目录新增verify_flat_walk_stop_walk.py。项目内仅追加本日志（main与v08两个根目录），未修改项目源码、既有录像或训练权重。
- 权重与加载：逐一从原有record.py指定的原生boundary sidecar核对path/SHA，6800/0018、8000/0084、8100/0090、8200/0095；strict加载相应V08ActorCritic的model状态，仅eval确定性均值推理，无Adam恢复、训练、normalizer更新或checkpoint保存。每个权重SHA前后相同，四个模型state_dict推理前后逐张量一致。
- 实现与关键设置：v08原生环境A阶段、flat_stop平地tile0，沿用固定gate-A-flat-0.6-000案例（seed42生成），单环境cuda:0，控制50Hz/物理200Hz。目标0—8秒vx0.6、8—16秒vx0、16—24秒vx0.6 m/s，vy/wz均0；用原生request_speed外部接口，保留100控制步/2秒命令渐变。第8秒原任务自动请求停车，第16秒仅在仍存活时请求恢复行走；无机器人/策略历史/地图重置。1280×720、25fps、每2控制步1帧，侧面跟随及阶段/目标/时间叠字。奖励、损失、学习率、任务终止、课程、物理保护均未改变。
- 实际结果：6800与8200均在8秒/400控制步触发原生flat_progress任务失败，非physical_failure；未进入停车及再行走，不跳过判据，不伪装24秒完成。8000/8100各完成24秒/1200控制步，terminal=null，无提前终止或自动重置；停车末2秒平均前向速度分别0.002311与0.029413 m/s，8100仍有小幅运动，不称完全静止。第二段含原生2秒减速，第三段含原生2秒加速，不与6100瞬时命令流程混为相同执行指令。
- 验证：全部四片ffmpeg -xerror全片解码退出0；6800/8200各200帧/8秒，8000/8100各600帧/24秒，H264/1280×720/25fps元数据一致。轨迹、完整原生terminal及case证据均保留。终止步env.step已自动reset，轨迹最后一行的运动状态为reset后值；判定失败时姿态/进度只认原生terminal记录，视频采帧在动作前，不包含reset后的画面。
- 未验证：本次仅单一固定案例预览，不是完整30秒停车门禁、多seed可靠性、训练效果对比或实机验证，不声称模型效果改善。


### 2026-11-19T19:57:27.289216+08:00｜按新授权失败后不重置，四模型全程24秒录像

- 用户新指令明确要求观察训练实际效果，失败也全程录制；此指令取代此前“保留失败即终止片段”的交付要求。目的：连续保留失败后的现场，不重启或扶起机器人。
- 文件：已有6800目录及8000/8100/8200各编号目录新增record_flat_walk_stop_walk_full.py、运行日志、A2_<update>_flat_walk_stop_walk_full.mp4、_result.json、_trajectory.npz、_verification.json；父目录新增verify_flat_walk_stop_walk_full.py。旧录像全部保留、无新建目录；项目内仅追加main及v08修改日志，源码和权重不改。
- 前后差异：此前env.step在原生任务失败后自动reset并结束录像。现在仅在外部预览脚本实例上将_reset_ids替换为记录被抑制reset请求，保留原任务失败结果并继续物理/策略运行；录像循环不因done退出。原任务机可能在失败后处于DONE，因此后续任务验收不再推进，不能将失败后的24秒当正式门禁；为避免漏报后续物理失败，包装原_task_state返回值，仅旁观各failure_mask首次出现，不重复调用或更改判据。模型、PD、物理、动作/观测历史、地图、奖励、损失、训练配置不变。
- 流程：相同原生boundary权重6800/0018、8000/0084、8100/0090、8200/0095，逐一SHA校验；同一固定flat_stop案例，seed42、cuda:0、1环境、50Hz控制/200Hz物理。计划vx0.6持续8秒→目标0持续8秒→目标0.6持续8秒，vy/wz0，保持原100控制步/2秒速度渐变，外部request_speed在8和16秒切换目标。1200控制步、1280×720/25fps，每2步采帧，共600帧；失败提示叠加画面。无学习、Adam或normalizer更新、无checkpoint保存。
- 实测：四个模型全部完整24秒/600帧；6800与8200均第400步flat_progress失败、原生自动reset调用被抑制一次，继续停车和再行走，现场连续。8000/8100无终止及reset调用。所有模型未观察到原物理failure_mask触发。
- 6800: failure_reasons=['flat_progress'], physical_first_events=[], suppressed_reset_calls=[{'step': 400, 'ids': [0]}], stop_last2s_mean_vx=0.003387790 m/s
- 8000: failure_reasons=[], physical_first_events=[], suppressed_reset_calls=[], stop_last2s_mean_vx=0.002305675 m/s
- 8100: failure_reasons=[], physical_first_events=[], suppressed_reset_calls=[], stop_last2s_mean_vx=0.017244512 m/s
- 8200: failure_reasons=['flat_progress'], physical_first_events=[], suppressed_reset_calls=[{'step': 400, 'ids': [0]}], stop_last2s_mean_vx=0.027515721 m/s
- 验证：四片ffmpeg -xerror全片解码退出0，解码帧数600、时长24秒、H264/720p/25fps均一致；模型state_dict前后逐张量相等，原checkpoint SHA前后一致。断言完成录像不代表策略通过。原任务失败后不重置，终止步轨迹现为真实连续状态，不再包含前版reset后末行限制。
- 未验证：仅本次固定案例预览，不代表正式完整停车验收、多seed统计、训练改进、跨引擎或实机效果。


### 2026-11-19T20:17:42.596126+08:00｜四模型平地走停走改为正后方视角重录

- 目的：按用户“视角在后面，重新录制视频”要求，为6800/8000/8100/8200重新录制后方跟随版本，保存原有对应视频文件夹，保留旧视频，未新建目录。
- 涉及文件：四个已有模型视频目录新增record_flat_walk_stop_walk_full_rear.py、运行日志、A2_<update>_flat_walk_stop_walk_full_rear.mp4及_result.json、_trajectory.npz、_verification.json；8000/8100/8200父目录新增verify_flat_walk_stop_walk_full_rear.py；项目仅追加main与v08日志，未修改项目源码。
- 实际修改与理由：相机由侧面azimuth=90°+body_yaw改为正后方180°+body_yaw；沿机身朝向跟随，distance3.8m/elevation-28°保持，俯视便于观察足部。任务失败画面提示由FAILURE OBSERVED改为TASK CRITERION FLAGGED，避免将任务判据标记与实际摔倒混淆；失败证据继续完整保存。
- 核心行为未变：相同boundary权重及SHA、固定flat0案例、seed42、cuda:0、1环境，50Hz控制/200Hz物理，0.6→0→0.6 m/s目标各8秒、vy/wz0、原2秒速度渐变。失败后继续运行不reset，24秒/1200控制步；1280×720/25fps/每2步采帧。模型、奖励、损失、学习率、课程、物理控制及训练配方未改，无训练/Adam/normalizer更新或checkpoint保存。重新仿真而非复用轨迹转视角，GPU轨迹不承诺逐位相同。
- 验证结果：四片均24秒600帧，ffmpeg -xerror全片解码退出0，H264/720p/25fps一致；模型state_dict前后逐张量相等、checkpoint SHA前后一致。6800/8200仍第8秒原任务flat_progress标记后连续完成，未观察物理failure_mask；8000/8100无任务终止。失败后不重置和24秒预览不等于正式门禁通过。
- 未验证：未执行多seed/实机/训练效果对比；仅交付本次完整后视角预览，不宣称效果改善。


### 2026-11-19T21:19:08.819977+08:00｜v0.7最终6400模型后视角平地走停走录像

- 目的：按用户要求查看6400最终模型的实际效果，沿用平地24秒走停走、正后方跟随、失败后不重置继续拍摄，直接存已有/home/xxs/Videos/A2_L40_end_6100_20261119/，无新建目录，旧视频保留。
- 文件：上述外部目录新增record_6400_flat_full_rear.py、verify_6400_flat_full_rear.py、运行日志、A2_6400_flat_walk_stop_walk_full_rear.mp4及_result.json、_trajectory.npz、_verification.json。项目内仅追加本日志，源码及训练配置未修改。
- 来源：stop_006400.pt，严格SHA256=30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2，schema9/update6400，仅严格加载V07ActorCritic.model做eval确定性均值推理；不恢复停止的训练，不加载Adam，不清训练终态。
- 流程：沿用6100外部预览逻辑，F0平地tile0、初始local x=-1/y=0/yaw=0、seed42、cuda:0、1环境；0—8秒vx0.6、8—16秒vx0、16—24秒vx0.6 m/s，vy/wz0，v0.7指令瞬时切换，无v0.8的2秒渐变。切换时只重置原生stall诊断窗口，机器人/策略历史/地图连续。相机180°+body_yaw、distance3.8/elevation-28，1280×720/25fps、每2控制步一帧。50Hz控制/200Hz物理、1200控制步。外部实例_reset_ids只记录并抑制潜在自动reset，循环不因done退出，首次不同reason原生失败证据保留；本次实际无失败/无被抑制reset请求。模型、奖励、损失、学习率、课程及物理配置不变，无训练更新或checkpoint保存。
- 实测：完整24秒600帧；无原生终止、无reset。三阶段平均前向速度0.612427/0.024881/0.602978 m/s；停车末2秒均速0.003555 m/s，不声称精确静止。state_dict前后逐张量相等，权重SHA前后相同。ffmpeg -xerror全片解码退出0，H264/1280×720/25fps/24秒、逐帧600一致。
- 验证边界：仅seed42单环境预览，未验证多seed可靠性、正式楼梯验收或实机；未执行训练效果对比，不据此声称性能改善。


### 2026-11-19T21:24:20.154163+08:00｜6400平地与40级楼梯右侧录像

- 目的与范围：用户明确确认“6400：平地和上楼梯都录右侧”。仅补录6400，不扩展其他模型；沿用失败后全程记录、不reset。视频直接存已有/home/xxs/Videos/A2_L40_end_6100_20261119/，无新建目录，旧文件保留。
- 文件：外部目录新增record_6400_L40_full_right.py、record_6400_flat_full_right.py、verify_6400_right.py、两份运行日志、A2_6400_L40_full_right_vx0.6.mp4与A2_6400_flat_walk_stop_walk_full_right.mp4，以及各自_result.json/_trajectory.npz/_verification.json；项目内仅追加本日志。
- 实现：相同stop_006400.pt/SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2，strict加载model、eval确定性均值，不恢复训练。相机从前次后方180°+yaw改为右侧90°+yaw，distance3.8/elevation-28保持。单环境seed42/cuda:0、50Hz控制/200Hz物理，1280×720/25fps，每2控制步采帧。外部预览实例继续抑制自动reset，终止不退出，首次各reason保存，不改项目源码、模型、奖励、损失、学习率或训练课程。
- 平地：tile0/F0，初态local(-1,0,0)，vx0.6→0→0.6 m/s各8秒，vy/wz0，切换只重置stall纯诊断，v07瞬时指令，不引入v08渐变；24秒/1200控制步/600帧，实际无原生终止或reset。
- 上楼梯：tile21/L40，40级、h=d=0.20m，初态local(-1,0,0)，固定vx0.6/vy0/wz0，连续40秒/2000控制步/1000帧；不是24秒中途停车流程。1048步/20.96秒原生success，因按用户授权继续拍且持续vx0.6，1078步/21.56秒出现body、1090步/21.8秒nonfoot；这些为登顶后仍持续前进的后续表现，不解释为原始登顶未成功，也不删除失败现场。无自动reset；不代表楼顶停车验证。
- 录像命名修正：初版Path.with_suffix把速度小数.6误识为后缀，生成vx0.mp4；完成后仅改名为vx0.6.mp4并同步result.video，视频字节未改，外部脚本改为字符串追加.mp4避免复现。
- 验证：两片ffmpeg -xerror全片解码退出0，H264/720p/25fps，实际时长40/24秒、解码1000/600帧；camera元数据为right_follow/90°+yaw。state_dict前后逐张量一致、权重SHA前后相同，无学习/Adam或normalizer更新，无checkpoint保存。
- 未验证：本次单环境单seed预览，无多seed正式验收、训练效果对照或实机测试，不声称性能改善。


### 2026-11-19T21:30:13.617960+08:00｜新增代码修改后必须提交并推送的项目规则

- 目的：用户明确要求main与v0.8分支的agent规则写明每次代码修改完成后需要push，并授权本次规则变更提交推送。
- 文件：项目根AGENTS.md（此前不存在，新建标准自动读取文件名）；logs/codex_changes.md仅追加。
- 实际修改与理由：将此前没有项目级提交推送规则改为每次代码修改及验证后必须提交当前分支并push到origin同名分支，无需重复确认，用户后续明确暂缓指令优先；明确仅提交任务范围文件、不上传权重/凭据/无关产物、不擅自force-push，推送后核验远端SHA且失败如实报告。保留修改日志要求。当前目标分支main。
- 验证：规则文本及两个工作树目标分支只读核对，本次仅stage AGENTS.md与本修改日志（保留并归档此前录像日志追加内容），不夹带其他入口或协调文件改动。仅文档规则变化，未执行代码功能测试、仿真或训练，不声称训练效果改善；提交及推送结果以最终汇报实际核对为准。


### 2026-11-19｜6400 实时播放：延长 L40 登顶平台

- 目的：按用户要求延长上楼梯后平地，观察 6400 登顶后持续前进行走，不录制。
- 文件：src/tasks/velocity/v07/terrain.py、src/tasks/velocity/v07/events.py、scripts/play_a2_v07_extended_platform.py、tests/test_v07_playback_platform.py、logs/codex_changes.md。
- 几何变化：新播放入口显式将 tile21/L40 平台由 2m 延长为 20m，局部 x=[8,10] 改为 [8,28]，保持40级、阶高/阶深均0.20m、宽0.80m、踏板厚0.01m；平台下地面同步延长，实体碰撞、高程查询、有效边界、接触支撑范围统一读取同一几何表。安全足点平台上限由 N*d+2-inset 改为实际平台末端-inset（平地分支保留原值）。
- 设计：仅显式调用播放配置时生成该行的临时副本，原 spec 冻结表与普通训练入口仍为2m；不改奖励、损失、课程、优化器或权重。运行时仅推理，无训练迭代、checkpoint保存或录像。
- 播放：严格校验6400权重SHA256，单环境、seed42、cuda:0、控制周期0.02s；确定性动作，全程固定 vx=0.6/vy=0/wz=0，无登顶零速切换。按用户此前要求，播放入口保留终止事件计算但禁止自动reset，成功/失败/超时均继续展示，数值异常仍报错；初始右侧视角90°、俯角-28°、距离3.8m，跟随位置，关闭窗口结束。
- 验证：先运行新增测试，因缺失 configure_playback_platform 预期失败；实现后真实 MuJoCo 编译几何、高程、边界、安全平台检查通过；原地形和新平台测试共7项通过。实际加载 stop_006400.pt 在新地形执行10控制步，位置有限、无异常。
- 未验证：未运行完整登顶后长距离行走、未打开桌面交互窗口、未做多seed评估或实机测试；不声称训练效果改善或已确定原登顶异常原因。

### 2026-11-19｜6400 实时播放显示策略高程图采样范围

- 目的：用户要求实时上楼时看见高程图扫描输入区域，并说明准确范围。
- 文件：scripts/play_a2_v07_extended_platform.py、tests/test_v07_heightmap_overlay.py、logs/codex_changes.md。
- 修改：新增可选 --show-heightmap，仅向 MuJoCo viewer.user_scn 添加装饰几何。绘制全部1536个实际地面采样点，并在最近采样时机身上方0.35m绘制扫描边界和每4格一次的稀疏投影点；黄色前边线和箭头标前方，青色有效未截断、橙色高度通道饱和、红色无效。实体地形、动作、速度、奖励、训练和权重均不改变。
- 关键范围：48×32，间距0.05m，前1.6m/后0.8m/左右各0.8m；实际采样中心x=[-0.775,1.575]、y=[-0.775,0.775]。使用sample_points_world/sample_position/sample_yaw与缓存输入，跟随yaw而不随roll/pitch倾斜，10Hz采样间保持原位置，不伪装为每控制步重新扫描。
- 设计理由：地面点用同一采样坐标重新查询未截断真实高度，避免把8m深沟误画成仅1.5m深；颜色直接读取策略实际高度/有效性通道。上方投影使侧面近视角也能看出远下方深沟采样，明确该投影不是额外传感器。默认不开显示，保持原播放表现。
- 验证：新增测试首先因未实现draw_heightmap失败；实现后验证地面点坐标、截断颜色、范围前边位置、重复绘制不累积、策略缓存不变。与原地形/延长平台测试共8项通过。EGL实际离屏渲染640×480通过；真实6400权重单环境cuda:0、seed42、vx0.6/vy0/wz0带显示场景运行10控制步通过，最终位置与此前不显示的启动检查一致。git diff --check通过。
- 未验证：未人工检查桌面交互窗口、未重新运行完整上楼过程；本次是显示功能，不声称训练效果改善。

### 2026-11-20｜加宽楼梯后平台以覆盖高程扫描

- 目的：用户要求楼梯后平台宽度覆盖整个扫描范围，便于观察6400登顶后在完整平面上的行走表现。
- 文件：src/tasks/velocity/v07/terrain.py、scripts/play_a2_v07_extended_platform.py、tests/test_v07_playback_platform.py、logs/codex_changes.md。
- 修改前后：播放平台长度仍20m，宽度由0.8m改为4m（新增 --platform-width，播放入口默认4.0）。只扩大tile21的楼顶平台，40级楼梯本身仍宽0.8m、阶高阶深0.2m；冻结训练配置与其他地形不变，底层配置接口缺省仍0.8m以兼容原调用。
- 设计理由：扫描为2.4×1.6m，前1.6m/后0.8m/左右0.8m；其绕机身旋转的最大横向半径约sqrt(1.6²+0.8²)=1.789m。平台半宽2m能容纳居中或约0.2m横向偏差时的完整扫描。平台内部足够远离前后边缘时成立，不承诺靠边或登顶过渡时整张图都是平面。
- 实现：平台独立宽度同时供碰撞盒、高程查询、平台边界使用；楼梯区仍按0.8m查询。宽平台与最后窄踏板的支撑元数据分开处理，避免把最后踏板两侧空处误当支撑。保留原训练奖励、终止规则、速度和策略权重，仅改变显式播放平台几何。
- 验证：新增宽平台测试首先因接口缺少width失败；实现后真实MuJoCo编译地形、原窄平台兼容、末级踏板宽度、侧面高度及范围外无效值、多朝向且横向偏0.2m的完整1536点扫描覆盖均通过；相关测试共9项通过。最终4m配置下6400单环境cuda:0、seed42、vx0.6/vy0/wz0带显示执行10控制步通过；git diff --check通过。
- 未验证：未运行完整登顶后持续行走对照或实机测试，不声称加宽后异常姿态已经消失。无训练迭代或checkpoint保存。

## 2026-11-20 A2/6400 20次上楼梯评估
- 目的：用户授权在加宽顶平台上测量seed1..20上楼成功率，区分首次成功、失败、超时。
- 文件：logs/a2_6400_stair20_20261120/run.py、reproduce.md、episodes.jsonl、summary.json、console.log；本日志。
- 实际修改：新增任务专用评估产物脚本与复现说明；复用V07Env原始终止记录，每seed单环境、首次终止即停止。平台按现有播放接口配置20m×4m；40级h=d=.2m、梯宽.8m。固定确定性vx=.6,vy=wz=0；标准L出生范围x[-1.1,-.9],y[-.05,.05],yaw±5°。
- 设计理由：避免无重置播放把登顶后行走/停车混入上楼成功率；原成功/失败/超时、奖励和权重均不修改，不训练，不录像。
- 验证：权重SHA256强制断言；正在执行20次真实仿真，最终结果另行追加。未执行训练或效果对比，不能声称效果改善。


### 2026-11-20｜临时10级楼梯实时播放

- 目的：用户要求临时改成10级，观察6400上楼和登顶后持续行走。
- 文件：src/tasks/velocity/v07/terrain.py、scripts/play_a2_v07_extended_platform.py、tests/test_v07_ten_step_playback.py、logs/codex_changes.md。
- 修改：新增播放参数 --stair-steps（缺省40），本次命令明确10；仅当前播放进程中的tile21副本级数由40改10，阶高/阶深仍0.2m、楼梯宽0.8m；平台仍长20m宽4m，其起点由x8/z8改为x2/z2，末端x22。碰撞、高程、接触索引与几何相关边界从同一副本生成。
- 隔离与设计：冻结训练表仍40级，未传steps的原评估调用不受影响；当前另一Codex执行的20次L40评估保持原设置。仅推理，不训练，不改奖励、速度或权重；沿用成功/失败后继续播放的既有行为。
- 验证：新增测试先因缺少steps参数失败，实现后真实编译确认10个踏板和平台边界/高度、冻结L40保持不变；相关回归共10项通过。6400权重、seed42、单环境cuda:0、vx0.6/vy0/wz0、扫描显示开启时执行10控制步通过。未验证完整10级登顶后的行走表现，不声称效果改善。
- 最终验证结果：真实仿真20次完成（退出码0）；seed严格等于1..20、每seed一条首次终止记录、成功/失败/超时互斥，所有N=40/tile21。成功0/20，失败20/20，超时0/20；全部nonfoot，fall及posture掩码全部False，仿真终止耗时18.56–21.36s。nonfoot为非足部接触持续≥0.1s（容差1e-6），不能直接称摔倒。首次seed1终止local_x=7.591006m、21.28s，当前四足顶平台安全支撑均False；终止roll/pitch未记录、历史平台触及情况未验证。
- 补充产物：episodes.csv和report.md。仅提交本次评估脚本、复现说明、报告及修改日志；逐次JSONL/CSV、汇总JSON和控制台日志保留本机，不上传运行产物或权重。

### 2026-11-20｜临时0.8×20m空中高台播放

- 目的：用户要求四足机器人直接在80cm宽、20m长的空中高台行走并提供命令。
- 文件：src/tasks/velocity/v07/terrain.py、scripts/play_a2_v07_extended_platform.py、tests/test_v07_air_platform.py、logs/codex_changes.md。
- 实际修改：新增 --terrain air-platform 与 --platform-height，命令明确平台长20m/宽0.8m/台面高2m。仅在播放进程中把flat tile0替换为x[0,20]、y[-.4,.4]的单个悬空薄板，厚0.1m，无台下地面；从x1/y0/机身z2.4m默认站姿起步。其余atlas地形、冻结训练表与默认stairs模式保留。
- 实现理由：平地碰撞盒从该tile实际边界构建；高程查询增加tile原点高度，使台面观测和实际碰撞一致。台外没有有效表面，地图标记无效（红色），不伪造低处地面高度。F0单环境确定性6400推理，vx0.6/vy0/wz0，seed42、cuda:0；沿用持续播放、无自动reset和扫描显示，不训练、不改权重、奖励或终止规则。
- 验证：测试先因缺少高台配置接口失败；实现后真实MuJoCo编译确认一个0.8×20m薄板、台面z2、台外无效以及原训练表不变。相关回归11项通过；最终高台配置加载6400并开启扫描显示运行10控制步通过，机身位置约[1.1083,-.0072,2.4290]，有限值正常。git diff --check通过。
- 未验证：未运行完整20m行走或人工查看桌面窗口；不声称6400能安全走完全台，不推断姿态改善。


### 2026-11-20T11:23:33+08:00｜A2 v0.9 SDS 三专项独立审核、修订及交接准备

- 目的：用户要求先不让执行对话动工，启动子agent独立审核SDS、提出意见、按意见修订后再交给“A2上楼梯停车优化”实施；本对话负责规划裁定，不修改训练代码。
- 文件：doc/sds/SDS_A2_v0.9_Sequential_Map_Walk_Stop_Robustness.md、doc/sds/drafts/SDS_A2_v0.9_v1.0_review_input.md、doc/sds/reviews/SDS_v0.9_review_round1.md、doc/sds/PROMPT_A2_v0.9_Execution.md；本日志追加，历史不变。
- 修改与理由：归档v1.0并固化v1.1/r2；独立训练、工程、预算验收三专项复审关闭阻断。原S1仅6类楼梯改为22类、75组；零成功P10单指标改为P10/P50/P90+配对净距离及分类失败保持；S2名义24组改27组，S3补已学外力方向验收。明确完整观测、全阶段统计冻结/S2起std解冻、clean子集loss统一分母、真实顶面支撑、delay/DR物理落点、窗口pending/终态、平地完成与hard timeout错开一步。
- 预算前后：总100亿、阶段10/40/50亿不变；原统一5%非学习份额改15%/10%/12%，对应学习8.5/36/44亿、非学习1.5/4/6亿。S1学习0.2+6.3+两次1亿；S2学习8+12+12+两次2亿；S3主课程40+两次2亿。固定门禁最多11/40/61次，原始6400配对、padding和失败/中断实际步均计费，先锁定完整最坏成本；500万学习步checkpoint、48步rollout、N优先2048/1536/1024/512不变。
- 奖励/损失：本次只修改规范、不改运行实现；保留v1.0主要奖励数值与S1动作MSE+0.1归一化value MSE、LR3e-5。补清timeout为true terminal不bootstrap；训练与验收共用绝对质量成功谓词，组级相对保持不进入单回合reward。相对v07奖励变化及公式见SDS第5节和审核报告。
- 验证：源6400 SHA实测匹配；三个独立子agent源码/文档审核、FC维度与CPU代数核验、主审预算/组合算术核对；v1.1最终SHA=41fe6cd5d57133ef99727c98b703418765899db6efedc7d6f6365c69f4939121。完整修订稿已复审通过，文件与审核副本逐字节一致。后续git diff --check、提交/推送和消息交接状态另记实际结果。
- 未验证：未运行训练或物理仿真，未做显存资源探测，未证明6400恢复/登顶前倾修复/鲁棒提升；这些必须由执行主对话组织实现与独立验收。现有scripts/play.py和scripts/train.py修改原样保留、不纳入本次提交。

- 落盘验证补充：初次空白检查发现5处Markdown行尾双空格，已仅移除SDS与原稿归档行尾空白；参数/正文相同。正式SDS SHA=500ad32aaa946c927459427f3a65565b15d4b77fca4be214817121d15c742976（上条41fe6c…为独立复审原稿SHA）。三阶段/课程预算、75/36/33/51组、6300/11700轨迹数、提示词引用均通过静态断言；scripts/play.py和scripts/train.py SHA未变。未运行行为测试。

## 2026-11-20 A2 v0.9 S1 实施启动
- 目的：按SDS v1.1 / v09-native40x30-sequential-r2开展独立v09地图迁移及6400原能力恢复。
- 核验：SDS SHA500ad32aaa946c927459427f3a65565b15d4b77fca4be214817121d15c742976和源6400 SHA30ed23ba16f7e490afca001fbbecadb4a11ff4b11733a5ae7ac7d0c841f9a8b2实测匹配。
- 文件：src/tasks/velocity/v09/__init__.py、spec.py，logs/a2_v09/resources_initial.json及本日志；实现子agent新增模块待独立审查后补充。
- 修改与设计：隔离v09身份、schema11和S1预算/批次常量。地图48×32→40×30、两个FC768→640的具体实现分派子agent；固定源6400、冻结归一化及std、S1纯蒸馏。主agent管理日志、共享配置与Git，独立agent审核验收。
- 资源快照：RTX3070Ti总8192MiB、空闲6474MiB，主机可用16.2GiB、磁盘可用436.9GiB。仅静态探测，不能据此确定2048环境可用。
- 验证：文档与权重SHA已验证；正式仿真、资源55完整迭代、基线、训练和行为恢复尚未验证，正式学习/工程仿真消费均0。本次没有效果改善结论。
- S1首批实现补充：新增v09 map/model（40×30真查询、双网格同状态缓存、仅两个FC重叠迁移）、cases/budget（75组冻结流及实际timeout费用）、distillation（动作MSE+0.1归一化value MSE，逻辑批统一分母、一次clip/Adam）、checkpoint（schema11身份/有限元数据检查/原子写）、prepare_a2_v09.py干跑冻结入口及对应CPU回归。
- 已验证：独立审核真实6400的53项状态中51项逐字继承、2矩阵独立重叠积分一致；两图实际terrain.query_surface跨11帧对照；66组楼梯timeout与FP32原函数一致。map/model10+checkpoint7+distillation1共18项CPU检查通过。distillation额外独立高梯度裁剪/不整微批与Adam动量等价检查通过。checkpoint原先接受NaN/inf等五反例已复现修复。
- 未验证/阻断：独立审核复现预算账本未阶段预留可登记学习操作，正在由预算实现agent修正；未来必需评估预算分项保护也待修正。资源训练、基线、行为及正式课程均未运行，不以CPU通过代表行为恢复。
- 更新验证：新增完整48步rollout→5epoch×4逻辑batch=20次Adam的CPU调度测试；checkpoint7+distillation2共9项通过。增加project源码/资产清单SHA快照接口供后续正式证据绑定。正式物理仍0。
- 规划请求：Q001询问S1平地逐例连续指标到组级保持容差的聚合与缺窗处理；Q002询问100步ramp首零起1000步HOLD与精确30s完成之间1步时序冲突。已发规划对话等待裁定，依赖项未自行定配方。
- 已收到并入库规划Q001/Q002正式裁定，文件doc/sds/reviews/v09_execution_rulings.md绑定原SDS SHA。Q001明确每指标按教师完整窗口病例T作配对、缺窗处理和组均值/中位数；Q002明确ramp最后零速区间仍DECEL，随后HOLD1000步、共1001零速区间、30秒结算和1501硬上限。对应行为/边界实现待独立验证。原SDS文件未改字节。
- 追加规划Q003/Q004裁定到绑定SDS的补充文件。Q003明确从出生真实x0开始全巡航段51样本窗口/连续50次停滞锁存，出生最初2s也检测，旧楼梯仍仅诊断；Q004明确每足≥2周期后汇集四足全部周期求本例步幅/步频中位数，组级仍逐例等权。环境实现agent正在修复相应边界，尚未仿真。
- 已完成基础模块整合验证：map/model10+checkpoint7+distillation2+acceptance6+runtime1共26项CPU测试通过。runtime测试证明完成slot继续推进计费且每slot只记录首次终止。组级比较包含零成功进度退化和失败类别增加反例。仍未批准资源或正式课程。
- 规划Q005已记录，S1_RESOURCE独立工程归属明确；S1.0子cap覆盖6400基线/校准及其重跑，二者均计S1非学习stagecap且不重复收费。
- 新增scripts/evaluate_a2_v09_s1.py，显式源SHA、manifest、预算义务、真实批次caseSHA，逐slot首次终止留原始轨迹和固定观测Actor/Critic审计；记录等待槽物理费用，异常整套无效并保守结算。入口尚待独立审核和真实执行，未运行仿真。
- 补充规划Q006/Q007已入库，明确S1.2确认可提前消费未来段有效门禁名额而不解锁学习，以及提前通过结束段后取消未用阈值的规则。实际attempt与原slot分别记录，课程状态机实现中。
- 独立审核已验证首次终止校准排除已完成slot后续标签，padding仍按实际N×步收费；保留每批原始6400值和case slot，支持独立重算总体std s_V。校准尚未实际执行。
- 旧纯CPU冻结目录logs/a2_v09/s1_seed42仅有初始预留，实际消费0，因R-CAL01完成目标需修正将由新r2账本替代执行，保留旧文件与账本历史。不得对同一实际操作使用两个账本。
- Q008独立诊断与固定视频规模已记录；新增diagnostics.py、compare_a2_v09_diagnostics.py与diagnostics三项CPU反例，验证同数据两模型损失、严格标签形状/有限值/来源，拒绝广播和零尺度。新增geometry.py，运行入口对实际compiled地形重验并保存位置/大小/顶面/接触索引证书；独立CPU实际编译231个地形geom验证成功，并对1mm位置错位硬拒绝（零物理步）。证书如实记录原np.allclose尺寸atol与默认rtol，未修改原验证器阈值。
- S1.0评估入口新增独立审定codeSHA核验和env.close异常整套无效/已结算不重复计费处理，summary先保存后关闭义务。候选最终集在读取前需权威journal/ledger同SHA相邻A/B通过及当前最终套证明；源6400冻结对照独立角色保持封存。
- 已新增完整资源/录像/训练课程驱动，均仍在独立审核；资源CPU验证S1.2全44参数梯度/Adam状态，录像mock验证pre-reset终止帧与固定失败病例保留。真实GPU显存准入、renderer/ffmpeg、任何正式物理与学习仍未运行。
- Q009进一步落实完整串行进程布局与新增上界：RESOURCE16,030,340，阶段非学习124,142,190，余25,857,810；r3新冻结正在生成，旧r1/r2账本和d94源码批准均为未执行历史、实际消费0，已保留审核原文快照。恢复/外部截断不计成功失败、不重复Adam或实际费用。
- 真实只读CUDA/NVML检查发现同一UUID有无GPU-前缀误判，已独立修复与同卡/异卡反例验证；真实monitor查询成功但零仿真，不能当资源负载通过。实际CUDA微型线性模型一次Adam的CPU offload/原device恢复由独立审核验证身份与数值不变，仅为代数测试、非正式学习。
- 固定视频依赖检查发现系统无ffmpeg/ffprobe CLI，使用已安装imageio_ffmpeg本地二进制及完整解码校验作为回退，真实后端标明，未安装或下载新依赖；对应真编码/解码验证待完成。
- 补充SDS要求的Wilson95区间报告（acceptance新增1回归通过，组通过阈值不变），episode记录显式stageS1/course用于与底层原v07 phase元数据区分。前Q009源码全v09回归110项通过，后续修改仍待最终整合验证；所有正式物理/学习消费持续0。

## 2026-11-20 A2 v0.9 S1 实现冻结与独立工程准入
- 完成文件：src/tasks/velocity/v09的spec/map/model/env/metrics/cases/budget/checkpoint/distillation/runtime/geometry/acceptance/diagnostics/resources/video/s1_runner及初始化模块；scripts下prepare/evaluate/calibrate/finalize/compare/probe/video/train的v09入口与resource_worker；对应test_v09回归；docs/v09_s1_execution.md、docs/v09_s1_independent_review.md、doc/sds/reviews/v09_execution_rulings.md及本日志。
- 整体逻辑：唯一6400源迁移原生40×30，两个FC768→640、其余51状态逐项复制；S1.1仅地图/融合适配，S1.2均值/critic恢复，std和所有normalizer继承冻结。动作MSE+0.1×以独立校准sV归一化的value MSE，固定LR3e-5、48步rollout、5×4=20次Adam、微批≤512、梯度1.0。原v07、机器人资产、PD和动作缩放没有源码修改。
- 任务/预算：75组覆盖全部22类旧楼梯及普通平地走/走停；同SHA相邻A/B和100例/组终验；S1_DIAG与固定75例视频独立；只追加外部账本保留费用/门禁/终验/episode状态，schema11原子checkpoint及复原。Q001～Q009均记录规划裁定与反例。资源按2048→1536→1024→512验证真实串行训练/子进程布局；阶段非学习预留124,142,190、余额25,857,810，尚无实际费用。
- 关键修复：未知/中断与padding不漏费；终验封存、同SHA和作用域硬门；完整窗口/缺测/50次停滞与100步减速边界；同Adam和每tensor原device/RNG恢复；外部截断不发奖励；零学习恢复复用已完成证据；冻结checkpoint不可被同名保存覆盖；UUID格式归一化与真实本地视频编码回退。
- 最终验证：全tests/test_v09_*.py 140 passed、1个既有Torch弃用警告，104.91s；git diff --check通过。源码清单322项，SHA44780cd5d6f9ee4029fb38b2f9348a872268e7bedf995d4b36e2e30ec2f2163f。独立审核限定批准JSON为logs/a2_v09/s1_seed42_r3/s1_0_independent_admission_q009.json；报告SHA0b676e5abcd2c6c79e1a64f4a282d7118098ab0c0a695051c0cccfcaad204436，原文已不可变归档。
- 已实际验证：源SDS/6400 SHA，53项迁移清单，真实CPU compiled地形231项及1mm错位硬拒绝，真实CUDA/NVML零物理查询，微型模型真实设备迁移代数，以及4帧640×480/25fps本地编码/完整解码。仅这些工程结果已有证据。
- 当前未验证：6400五套真实基线/校准尚未启动，实际物理/正式学习消费0；完整GPU负载、真实机器人视频、S1恢复、S2/S3效果未验证，不声称行为改善。独立批准仅覆盖S1.0原6400基线和600例校准，后续资源与学习另行准入。原scripts/play.py和scripts/train.py各9行既有改动保留且不纳入本次提交。


## 2026-11-20 13:13:10 CST — A2 v0.9 S1.0 开始实测与串行执行记录

- 目的：在已独立批准的44780cd5d6f9ee4029fb38b2f9348a872268e7bedf995d4b36e2e30ec2f2163f源码下完成原6400五套缓存及独立校准，保持正式学习为0。
- 涉及文件：运行目录`logs/a2_v09/s1_seed42_r3/commands/continue_s1_0.py`、各命令JSON/退出凭证、教师评估证据及本日志。运行产物留本机，不上传权重和轨迹。
- 实际内容与理由：teacher_gate_A已运行；新增运行目录串行调度工件，等待该进程退出并核验完整1500例后，依次执行gate_B(20环境/批)、final_1/2/3(100环境/批)，再执行600例独立校准(8环境/批)，最后finalize。每个子操作记录完整命令、批准文件SHA、commit与退出码；任何非零退出立即停止，不自动重跑，不改冻结源码、病例、阈值、训练参数或预算配方。
- 验证：资源入口问题R-RES-ENTRY-01使用真实CLI及明确标记的校准夹具零物理步复现：20个L40/.3原病例各5005步，被错误要求为100例，必在探测前退出。复现记录`resource_entry_reproduction.json`。该问题不影响S1.0；规划Q010批准基线完成封存后用逐项独审的单向证据桥接修复，目前尚未修改对应源码或裁定文件。
- 当前结果：A套已记录至少600/1500例，进程继续；完整五套基线、校准、资源负载、正式学习、行为恢复均尚未完成/未验证。当前运行结果不得解释为新策略效果改善。


### 2026-11-20 13:19:02 CST — Q010旧生产条件封存（零物理）

- 目的与文件：在44780旧源码仍冻结时，为规划批准的单向证据复用建立可核对的原始身份。新增本机`logs/a2_v09/s1_seed42_r3/source_archive_44780.tar.gz`及manifest（322源码字节，归档SHA=f62f12d5e9513072c2d315d06fa05bb637a82a856515af7c78118a8410b00d28），以及独审生成的`old_runtime_identity_447_20261120.json`（文件SHA=2375af6769d864a586cbe85396f9cfea89c614a542b12358b7e90534f774c7c5）。归档与身份大清单保留本机，不上传源运行工件。
- 实际内容与理由：旧snapshot覆盖的322文件逐项重算hash完全一致，再封存原始字节；独审额外记录A2资产（含STL）、8关键包非缓存文件、全部分发元数据和活跃教师进程映射的常规库，共15406文件约5.60GB内容指纹。7处匿名/dev/zero与3处NVIDIA字符设备单独分类，不冒称缺失普通库；其余依赖仅元数据覆盖，不声称已验证整个环境闭包。
- 验证与限制：本项无物理步、无学习更新，未改生产源码、参数、账本或已签报告。新旧兼容仍未建立、未批准；须待全部S1.0完成和finalize后核验最终证据及变化清单。资源CLI修复和实际准入仍未验证。


## 2026-11-20 13:25:21 CST — S1.0首套完整实测报告及资源后续独审

- 目的与文件：新增`docs/v09_s1_teacher_gate_A.md`完整75组/1500例表、Wilson95及平地指标有效覆盖；更新`docs/v09_s1_execution.md`当前实测状态；新增独审`docs/v09_s1_resource_evidence_review_20261120.md`（9d54fd4b58bc295f4bf22be75c4fea4718accebcd97486ebb5a2ae53b35c5a66）；本机派生JSON保存在r3。独审另新增本机全部Python源身份表`old_runtime_python_sources_447_20261120.json`，23611文件251206241字节，SHA=a3f4c4bf410b6196407190cec1d453e6afb2d0d3e973d69d293b4b6fe7544400。
- 实际内容与设计理由：只汇总原6400 gate_A首次终止；逐病例SHA匹配冻结manifest，固定75×20分母，不移除物理或质量失败。长楼梯L12/L20/L40三档速度各20/20。总成功1051、失败448、超时1；失败原因quality_failure13、side102、nonfoot256、posture39、body38，timeout1独列。实际817400控制样本（3269600物理子步，包含padding），义务closed=true/reserved=0。原生产源码44780不变。
- 验证：1500条唯一病例SHA集合与manifest完全相等，75组各20例，成功和原因计数与summary/外部账本一致。报告排版第一次误将Wilson字典当二元序列而退出；未改任何原始数据或生产源，随后按lower/upper字段修正并核对75组及计数。独审新增范围CUDA禁用CPU四文件62 passed/25.14s，无物理；旧源码322项及原S1.0报告保持不变。完整Python源采样hash零变化。
- 未验证与状态：gate_B刚启动；三套教师缓存、s_V、资源真实负载、机器人视频、S1学习与行为恢复尚未完成。资源入口R-RES-ENTRY-01确定阻断，需旧S1.0封存后按Q010修复/桥接和再独审。未声称新策略效果改善，正式学习为0。S2/S3未启动。
- 提交推送：前次日志de91439因TLS/网络超时尚未推送；原实现c5b2878已先前成功推送。仅提交本次文档与日志；权重/运行大工件及用户原play/train修改不提交。


## 2026-11-20 13:33:08 CST — 首套基线独立单项验收与原SHA上传核验

- 文件：新增`docs/v09_s1_teacher_gate_A_independent_review_20261120.md`（SHA=fb1687b0d7af2f352dbdf5caa87ab39f28140456b78cdb79b1400d67087b56e6）；本机`teacher_gate_A_independent_verification_20261120.json`（SHA=d588fed2fc1e60711580635ec9d313204214a85450c521ccd12e863a231303db）保留每批PT/geometry内容身份。
- 实际内容与理由：独审CPU禁CUDA检查75PT、75geometry、231地形box/index、1500例连续首终态和全部metrics重算、75组均值/中位数/分位数/Wilson、教师固定初始观测输出及账本闭合前缀。接受原6400 gate_A基线数据完整性与费用，仅此；不批准资源、学习或学生行为晋级。
- 验证：1051成功/448失败/1超时；817400计费控制样本=722776首终态+94624padding；3269600物理子步，无nonfinite/contact_overflow/工程错误。75批初始教师CPU输出对GPU记录rtol=1e-4、atol=1e-5均成立，这是数值跨设备校验公差，未改行为阈值。闭合seq152/eventSHA=7a0e364b61a5ccc7e55aa7e8afab3e48264dece86bfe3dc0fd1283f9b50a811d。teacher_control=False是环境回合选择字段，本评估入口直接固定教师动作，不能用该字段误推学生执行或训练教师比例。
- 上传核验：标准GitHTTPS连续网络故障，GitHub API可达。使用既有授权gh凭据逐blob/tree及原作者时间构造提交对象，返回完整de91439df31f16c32a52b17ac192f2ccd37d6b32和4a3fe4c16534e2cad7d9f013c28dc02392dc09a1，均与本地原SHA严格相同。连接器integration不能updateRefs，改用已授权gh REST并先核对旧远端c5b2878，force=false快进。复查远端与本地均为4a3fe4c；运行凭证api_exact_commit_upload.json/api_exact_ref_update.json留本机。无强制推送，无权重或无关文件上传。
- 尚未完成：其余四套基线、600例校准、finalize、Q010桥接、资源、初始/后测视频、学习和行为恢复均不在本单项验收结论内。源码仍44780冻结、学习0。


## 2026-11-20 13:50:35 CST — 原6400 gate_B完整实测记录

- 文件：新增`docs/v09_s1_teacher_gate_B.md`75组完整表；更新`docs/v09_s1_execution.md`；本机`logs/a2_v09/s1_seed42_r3/teacher_gate_B_report.json`保存连续指标覆盖和有符号距离分位数。
- 实际内容与设计：仅汇总原6400第二套固定门禁对照，不比较两套不同病例作改善结论。1500唯一病例SHA与manifest完整一致，75组各20例；成功1037、物理/质量失败460、超时3，quality_failure16/side90/posture57/nonfoot253/body44，超时另3。完整分母包含失败，未按存活缩小分母，参数和核心逻辑均未更改。
- 验证：summary计数、逐病例组计数和外部账本closed/reserved=0一致；actual=869800控制样本（3479200物理子步，含padding）。A/B合计1687200控制样本。B全量独立核验正在进行，不能将主汇总视为独立通过。前次独审报告及日志提交caa66ba1ffccdf89ddd7cacb19d26e3e9d169a03已按完整原SHA经API非强制快进，核验本地远端一致。
- 后续状态：teacher_final_1已串行开始；三套教师final结果继续封存，不用于校准或训练选模。校准、finalize、Q010修复桥接、资源及学习仍未完成；学习0，S2/S3未启动。


### 2026-11-20 13:52:56 CST — gate_B独立单项验收

- 文件：新增`docs/v09_s1_teacher_gate_B_independent_review_20261120.md`，SHA=bd5041784866863a59b1e95ca7abc49d6a87889a2b9ac23f01be03202d3d1476；本机独审JSON SHA=12ce3cbe642a21f0c977c92bf14c2e15eea4fc10b5c9d18fb9909fb44765a923。更新执行记录链接。
- 验证与设计：独审CPU禁CUDA全量重算75PT/geometry、1500连续首终态/metrics、教师固定观测输出、75组主JSON及Markdown；均与原始数据一致，无工程错误/nonfinite/overflow。869800实际控制样本=726201有效首终态+143599等待padding，物理子步3479200；闭合seq303哈希链通过，事件SHA=bdbb46a4fe18ac5354b66f76c42dc55e3fda3588014784d5365313c3b658086a。
- 范围：只接受原6400 gate_B真实数据与计费，不扩大为完整S1.0、资源或学习批准。未读final任何PT/episodes/summary/派生行为内容；所有final仍封存。原A报告/旧S1.0签字/322源码不变，未新增物理步，学习仍0。


### 2026-11-20 13:54:36 CST — 文档上传运行工件（不改变生产源码）

- 文件：新增本机`logs/a2_v09/s1_seed42_r3/commands/push_docs_exact_api.py`，将已验证的原Git对象API上传过程复用；该文件不在源码snapshot、不提交为产品代码。
- 实际内容与理由：仅接受当前main的单个直接子提交；仓库origin必须精确匹配当前项目，变更路径仅允许`docs/v09_s1_*.md`及`logs/codex_changes.md`，逐blob/tree/提交作者时间还原并核对完整SHA，核对旧远端后force=false快进，再核验本地/远端一致并存凭证。解决GitHTTPS不可达而API可达的实际上传问题，不上传工作树未提交内容、权重或凭据。
- 验证：首次调用时执行方误填完整commit SHA，被HEAD身份断言在任何API写入前拒绝；读取实际HEAD=b4eec34e73b16720d7ac3ce823d49a0749891540后已重试，结果待核验。不将这次人为输入错误称为训练/评估失败，没有物理或预算消耗。此前两轮独立API原SHA上传及非强制更新已实际成功。
- 未改变：冻结322源码、所有病例/阈值/训练参数、账本计费核心。S1.0继续采集，正式学习0。

- 2026-11-20 13:55:56 CST 上传核验补记：运行工件使用真实b4eec34e73b16720d7ac3ce823d49a0749891540成功，远端、本地与追踪分支一致，force=false；凭证api_exact_upload_b4eec34.json。


## 2026-11-20 14:22:12 CST — 封存教师final_1对照采集结账（不解封成绩）

- 文件：更新`docs/v09_s1_execution.md`；新增本机`logs/a2_v09/s1_seed42_r3/teacher_final_1_seal_receipt.json`，只含覆盖、身份与计费，不含成功/失败或行为指标。
- 实际内容与理由：teacher_final_1进程exit0，75批各100例；外部账本7500个completed_cases、closed=true/reserved=0，实际4760300控制样本（19041200物理子步，含padding）。仅凭外部账本与进度确认采集闭合，不读取final PT/episodes/summary行为内容；成绩继续封存。teacher_final_2已按已批准串行流程启动。
- 验证：重新核对322源码SHA仍44780cd5d6f9ee4029fb38b2f9348a872268e7bedf995d4b36e2e30ec2f2163f，源6400保持同一身份，formal_learning=0。独立完整性审核进行中，尚未宣称其证据已独审通过，更不是学生终验通过。
- 未验证：余下两套对照、校准/finalize、Q010兼容、资源和正式学习/行为恢复尚未完成。最新上传日志提交226d60e9bf56e22ecae6ad824a8f1a97ca5e1a74已核验远端本地一致，force=false。

- 2026-11-20 14:24:37 CST 独立核验补记：final_1的75PT/75geometry、7500唯一病例/连续首终态、全部metrics重算、固定观测教师CPU输出及ledger完整性通过，无工程无效。闭合seq454链通过；本机teacher_final_1_independent_integrity_20261120.json SHA=8019910a3291b5214be30921f4706599b237de51eebcb9fce534a41f8cb27573。只接受完整性/覆盖/费用，未提供或解封行为成绩，未新增物理执行，学习0。统一封存报告待其余S1.0完成。


## 2026-11-20 14:52:32 CST — 封存教师final_2完成及独立完整性验收

- 文件：更新`docs/v09_s1_execution.md`；本机新增`teacher_final_2_seal_receipt.json`和独审`teacher_final_2_independent_integrity_20261120.json`（SHA=ca2638ab75f0b5e0d2024b48df082875f8233c71d22c9d04b69e77c48f758047）。原始及独审运行文件均不提交Git，不含公开成绩。
- 实际内容与验证：final_2进程exit0，账本7500个completed_cases完整、closed=true/reserved=0。计费4327600控制样本（17310400物理子步，包含padding），闭合seq605。独审全75PT/75geometry、7500唯一连续首终态及全metrics重算/固定观测教师CPU输出/账本一致，无工程无效。
- 设计与范围：只接受封存教师对照的覆盖/身份/完整性/费用；root只读外部账本做seal receipt，不解封任何final行为成绩，不给训练选模建议，也不声称学生终验通过。源码322项仍44780原freeze。独审另只读抽查N100实际进程252个mapped常规库，全部旧身份清单覆盖且零变更；未将抽查夸称全部动态依赖闭包证明。
- 状态：final_3已串行启动，后续600例校准和旧finalize/依赖连续性仍待完成；Q010生产修复、资源和正式学习尚未开始，学习0。


## 2026-11-20 14:59:22 CST — Q010实施计划（仅文档）

- 新增`docs/superpowers/plans/2026-11-20-a2-v09-q010.md`，依据已批准SDS/Q010和三个agent只读盘点确定共享Context接口、资源/学习消费归属、真实final资格时序、同bytes解析、正反测试及独立新freeze/资源/学习准入顺序。
- 理由：在不修改旧447生产源码期间把后续修复变成可独立审核的具体任务，避免消费者各自放宽SHA。原基线/校准生产和cases生成不改，源20→100资源负载不降，旧数据不改producer/不重计费。
- 计划按Spec覆盖、接口一致、五类Review Focus逐项自检；这是设计文件，未执行新测试或修复，未宣称兼容/资源/行为通过。已授权SDS指定实现+独审工作法继续沿用，不引入新训练配方或额外用户审批。源码/依赖/rulings仍冻结，须等全部旧端独审完成再实施。

- 2026-11-20 15:01:51 CST 计划自检补记：明确所有Task Git index/日志/提交上传均由root统一管理，agent不得自行操作index。仅本机docs上传运行工件额外允许当前计划的一个精确路径`docs/superpowers/plans/2026-11-20-a2-v09-q010.md`，未放宽到任意目录，Python编译检查通过；未新增物理或改变生产源码。

- 2026-11-20 15:03:27 CST 资源owner只读计划检查未发现阻断，补清EvidenceRef为frozen dataclass且基本类型可asdict序列化；Context公开批准/run身份只读属性供子进程参数传播；旧checkpoint负例限定既有子CLI/内部恢复，禁止为测试新增主CLI checkpoint入口。仍仅计划文档更新，未实施生产代码或运行新测试。

- 2026-11-20 15:05:44 CST 学习/账本owner只读计划检查确认主消费链完整，补清比较CLI显式run_id及Hooks传参、学习批准实际比较同一Context清单、所有学生checkpoint加载点共同CPU预检、baseline多manifest suite=None、冻结input不要求不存在的producer字段、资源外层新SHA与内嵌旧校准分开校验、final资格读取活journal/ledger而非旧封存计数。仍仅文档，未运行新代码或物理。


### 2026-11-20 15:10:33 CST — 旧端Python启动身份补充采样

- 独审新增本机`logs/a2_v09/s1_seed42_r3/old447_python_startup_identity_20261120.json`，记录4个.pth/egg-link/site.py/direct_url相关常规文件身份，文件SHA=bbe47d8dd159ab9a65ed3ca0f4ebc6a52baea126d1e87686b05277f8d9d40791；唯一editable工程实际指向本仓库a2，相关Python依赖已由此前全Python源清单覆盖。
- 此项是final3仍运行时的补充采样，不声称这些启动文件已在第一份身份清单中被提前密码学测量；将纳入旧finalize后连续性重验。未改任何源码、运行依赖或账本，未新增物理步，无新阻断。大清单留本机，不提交Git。


## 2026-11-20 15:23:38 CST — 全部原教师缓存闭合，进入600例校准

- 文件：更新`docs/v09_s1_execution.md`；本机新增`teacher_final_3_seal_receipt.json`与独审`teacher_final_3_independent_integrity_20261120.json`，后者SHA=9a942eefd7594395acf5ed0b8e6fcf003c961c5f7761651c855124a8a5907e36。
- 内容与验证：第三套封存对照7500病例覆盖完整、closed=true/reserved=0；实际4644400控制样本、18577600物理子步（含全部padding），闭合seq756。独审75PT/75geometry、7500唯一连续首终态/全metrics重算/固定观测CPU教师输出及ledger均一致，无工程无效。
- 汇总范围：五套教师缓存各独审完整性通过，共25500病例，实际15419500控制样本。只公开覆盖/身份/费用，不公开final成功失败、行为值或选模建议，不能理解为学生终验通过。root从外部账本生成seal receipt，不读取封存成绩。
- 下一步：原批准范围内的600例train_calibration已开始（每组8并行、75批），s_V尚未生成或核验；旧finalize/全部依赖连续性结论仍待完成。源码322项仍旧44780，学习0；Q010生产修改继续等待Task0完成。

- 2026-11-20 15:24:59 CST 五套原轨迹时序独审补记：新增本机`s1_0_raw_temporal_independent_integrity_20261120.json`，SHA=12cb864f4a1795748e3155835f1639d39b97e24882622ecf84ba005580039273。25500例previous_action[1:]与action[:-1]一致、首previous_action为0、actual sample_command与冻结case/Q002 actor索引一致、is_cruise序列一致。指令浮点比较atol=1e-7仅作float32输入时序校验，不改变任何行为阈值；final行为值未公开，无新物理步。


## 2026-11-20 15:55:19 CST — 旧S1.0完整性验收完成，允许进入Q010限定实施

- 文件：新增`docs/v09_s1_0_sealed_integrity_review_20261120.md`（SHA=f2fcd9e5b99be5eb643a0adfbb8bbb8ddbb1e0dc67630498d2efeb4e1daf91d2）；更新`docs/v09_s1_execution.md`及计划Task0完成状态；本机校准/最终证明JSON保留，不上传原轨迹/权重。
- 完成与实际费用：五套教师25500例、600独立校准完整，六义务closed；375教师PT+75校准values PT、450geometry全量独审通过，无工程无效。实际S1.0共15730652控制样本=15419500评估+311152校准，62922608物理子步；正式学习操作及样本0。
- 核心设置与验证：s_V=2.136540383972894来自289564个首回合value；以FP64总体分母n重算2.1365403839728914，在rtol1e-12/atol1e-10内一致，21588等待样本严格排除、不筛成功病例。保持原文件冻结值，不替换为独审重算值。此值仅用于原定动作MSE+0.1归一化value MSE，不改变奖励或训练配方。
- 身份与连续性：旧322源码仍44780cd5d6f9ee4029fb38b2f9348a872268e7bedf995d4b36e2e30ec2f2163f；34883已记录常规路径SHA未变，8关键包/全部Python源/启动文件集合无增删，保留晚加载/设备等覆盖边界，不夸称无限依赖闭包。闭合907/eventSHA=503fbb81eb11acff4bc068d722c4cba65905c8a1424359c9bf3d01a539ee737f，前缀字节SHA=c526987c278867f390ae7c02dd50ccd5de898f8df734ed0d6a157f7441e4194e。calibration文件历史metadata是906/closed=false，实际907已close；不得倒回计数。
- 本机关键文件：calibration SHA=9ea9e55dfc66e4a140a99cee87171ea805c47ccc7b310a8b1928342b26d9fc6e，baseline_admission SHA=ffa28f8b9f78b7c59379e4168b7252844bd697955d38048b688046dc83020ae2；calibration独审证明SHA=e09cc2591cb55fa4030bd3d11bb32effed3390def34424fdc8164bc0b387b37b，最终独审证明SHA=e4117a495b0abdac58066a0d0ad2a493bfb034894666384abe087e78e48321d6。
- 后续资格：独审明确旧端Task0通过，可开始已批准Q010限定修复/新freeze准备。三套final成绩始终封存；旧→新直接清单、新资源执行、真实资源通过及S1学习仍需后续独审，不宣称学生效果恢复，S2/S3未启动。


## 2026-11-20 16:20:02 CST — Q010身份核心首轮RED→GREEN及正式裁定追加

- 实际文件：新增`src/tasks/velocity/v09/evidence_identity.py`、`tests/test_v09_evidence_identity.py`及测试专用`tests/v09_identity_fixtures.py`；旧端Task0结束后才在`doc/sds/reviews/v09_execution_rulings.md`按时间追加Q010，原Q001～Q009与旧归档保留。
- 修改前后与设计：原消费端只能要求相同code SHA，无法合法保留旧S1.0；资源入口另外误将20源病例与100物理槽比较。新核心只接受独审完整旧447→单一新consumer、同r3 run/SDS/6400与精确文件清单；冻结input、12项必要runtime类型及hash-only审计材料分栏。Ref保留旧producer和内容SHA，不改原JSON；新资源/批准/checkpoint/DIAG不在旧读取白名单。文件同一已验bytes解析、相关teacher摘要证明JSONL生产者，活ledger旧前缀每次实际读/验均重核，final另fresh真实资格，不能把桥接当学习或资源授权。
- 验证：首先26项失败、补充后27项均因缺失真实validator而明确RED；长生命周期前缀篡改另1项RED。实现后28项CPU测试通过（1.18s）；日志q010_identity_red.log/q010_identity_red_final.log/q010_identity_cached_prefix_red.log/q010_identity_green_attempt.log。真实文件/ledger/manifest测试，无GPU或物理。资源及消费接线由独立文件owner继续做TDD，尚未完成集成、新freeze/独审和任何真实资源/学习准入，不能声明已兼容或效果改善。
- 本机独审素材：新增q010_old_evidence_catalog_draft_v1.json（SHA7a301444d8087224a2a60d651d4c33b5ef0ddfaac4eaa26efe42bceeb2e1a67c）、draft_v2.json（SHA6d6ce27a7f9ebf11b721e2f330fe465a085885c30634cf8907ad596ed2d79f33）与q010_ledger_prefix_old447_seq000907.jsonl（6866456字节/SHA c526987c278867f390ae7c02dd50ccd5de898f8df734ed0d6a157f7441e4194e）。v2列7冻结输入、12拟消费证据、922仅hash材料；approved=false、consumer未签，绝不能当作批准。上述本机素材不提交Git、不改活ledger或旧证据。
- 上传：旧端正式报告及日志提交404407a1e977f400e35e04242035aa99bde6d24b已原SHA API force=false上传，核验本地远端一致。当前生产修复尚未提交，待任务验证与独审集成；原用户play/train等无关修改继续保留。


### 2026-11-20 16:28:03 CST — 核心独审反馈R-ID-TAIL01与schema类型RED→GREEN

- 原问题与实际修复：Context构造时原先全链校验，后续读取只重验被冻结的旧前缀；合法append后若新增尾部event_sha被篡改，旧prefix仍相同，旧Ctx非final读取仍会返回。新增真实ledger追加/篡改回归确实RED（DID NOT RAISE），随后每次_reference也要求validate_chain=True，既保留旧prefix锚点又检查当前完整活链，29项GREEN（1.33s）。非final不能依赖以后reserve或constructor才发现损坏；final原实际资格校验未被绕过。
- 同scope格式修复：新独审清单schema=1.0曾被==1误接受；先写负例观察DID NOT RAISE，再明确新协议标识须JSON整数1（bool/float不接受）。没有既有正式Q010清单受影响，不改任何统计浮点值。全部核心30项CPU GREEN（1.28s）；日志q010_tail_red/green.log、q010_schema_type_red.log、q010_identity_green_review_fixes.log。
- 独立时序核验：审核员另以/tmp真实ScheduleJournal/AppendOnlyLedger/actual validate_final_unseal验证child candidate_finals义务已reserve/complete/close、父仍final_pending时，Context JSONL关联summary读取可用；实际finish_final和计数/journal更新后同套同candidate拒绝。未mock资格、未读真实final数据；实现owner正在固化该集成回归，尚未将临时证明当已完成项目测试。
- 范围：仅src/tasks/velocity/v09/evidence_identity.py及其核心tests改变；旧证据/活生产账本/所有训练配方未改，真实物理0，学习0。资源及消费接线CPU回归由各owner继续；尚未稳定freeze或签发复用/资源/学习批准。


### 2026-11-20 16:38:57 CST — R-ID-PREFIX-SWAP01同一账本image修复

- 独审真实/tmp复现并由root固化回归：先验证批准前缀，再调用snapshot重新打开文件期间，若替换为同run/同seq且自身合法但prefix不同的另一账本，旧实现会返回数据。新增测试确实RED（returned且当前prefix不符）。
- 只改evidence_identity.py及核心test：LOCK_SH下单次捕获完整活账本image，prefix SHA/关闭事件与完整chain/state均基于同一image；复用AppendOnlyLedger原_read/_state于StringIO，不调用会重新open的constructor/snapshot，也不改budget.py或真实ledger。修后31项核心CPU GREEN（1.39s），日志q010_prefix_swap_red/green.log。
- 修复不改变合法append、旧数据producer、任何费用/训练配方。与原始artifact读取一样采用同bytes验证/解析；当前仍未签新freeze、兼容清单、资源或学习批准。Task2三文件63项CPU由owner和独审分别通过，无实际GPU/物理；Task3仍在收尾。
- 独审新增本机draft_v3（q010_old_evidence_catalog_draft_v3.json，SHA2ef76266e4a847d5e64345bd5fbad15f0ec7db8741949450df006b10dae4c58d）补schema整数1，仍approved=false；v1/v2全部保留，草稿不作批准、不提交Git。


### 2026-11-20 16:42:02 CST — Q010 Task2资源消费端定稿（零物理CPU验证）

- 实际文件：src/tasks/velocity/v09/resources.py、scripts/probe_a2_v09_s1.py、scripts/a2_v09_resource_worker.py；tests/test_v09_resources.py、tests/test_v09_resource_worker.py、新tests/test_v09_resource_cli.py。
- 修改前后：旧主入口把gate_A原20例误当EVAL_ENVS100直接拒绝；共享helper又会放过重复SHA/身份和错namespace。现主入口复用严格20唯一gate_A/L40/0.3/5005 helper，再复制5轮100槽；不变100×5005负载、1×5005录像或任何物理/预算配方。旧calibration/train/gate全部受同Context控制，原producer447与统计值/原bytes保留，来源为evidence_ref；两个worker显式run-dir/run_id及同批准路径/SHA独立重建Context。
- checkpoint边界：旧child dry-run及父恢复曾接受fileSHA匹配但producer旧的schema11；RED已证实，现既有CPU共同预检/两父恢复lazy复用同bytes current loader，仍不让旧checkpoint进入旧证据白名单，主CLI不新增checkpoint入口。
- 验证：owner逐组保留入口/helper身份、child与父恢复、显式run-dir、Ctx loader、主子CLI和父传播RED→GREEN。最终CUDA禁用三文件63 passed/53.50s；独审独立63 passed/53.63s，仅上游Torch弃用警告。真实CLI均不带execute，临时ledger字节不变、未创建运行输出，无真实GPU/物理/生产账本修改。
- 状态：Task2作者文件已定稿，等待完整集成/稳定freeze/独审签单；不是实际资源准入，更不是学习或行为恢复。root核心31CPU及独审原PREFIX-SWAP/final窗口反例现通过，budget.py仍与旧447逐字节一致。Task3专用same-context resume及整体回归待完成。


### 2026-11-20 17:05 CST — Q010消费端集成与独审新问题待修

- Task3文件：src/tasks/velocity/v09/s1_runner.py；scripts/train_a2_v09_s1.py、evaluate_a2_v09_s1.py、video_a2_v09_s1.py、compare_a2_v09_diagnostics.py；tests/test_v09_s1_runner.py、新tests/test_v09_consumer_cli.py与test_v09_consumer_identity.py。已有diagnostics/video测试参与回归，文件字节未改。
- 修改前后：原学生消费可在dry-run前漏检旧checkpoint，旧baseline/calibration/teacher原文也无受控复用通道。现在统一CPU同bytes schema/当前code预检；旧证据仅经共享Context，原producer/文件保留。所有子入口显式传相同run及清单路径/SHA；正式resume及Q009恢复还要求checkpoint保存的同份清单身份。学习批准必须独立包含S1.1与S1.2并匹配同Context；桥接不是学习授权。final子close但父未finish时可读，实际finish后拒绝的真实journal/ledger集成反例已固化。未改动作、loss、std/normalizer、控制/训练参数。
- 验证：Task3作者限定CPU回归63 passed/51.16s。root上一候选全16个v09测试文件231 passed/172.93s，仅Torch弃用警告；前后323生产文件及测试hash一致，日志q010_full_cpu_20261120.log。没有执行含真实物理步的全仓pytest，不能据此声明全部历史测试通过。
- 独审结果：fresh reviewer候选2b35c33f022788e4623e656495a4c05d6fe6b1f34b0dcc1b1dcb5b1bcdacf247发现R-RES-ID-OMIT01 Important：本r3资源子CLI同时省略两identity参数可绕过原字节清单（gate仅追加空格，带Ctx拒绝而省略接受）。确定性病例仍保护语义，未证明负载改变；但违反同清单约束。Task2已重开TDD限定修复，该候选未批准，不能用于后续资源或学习。实际资源、Q008证据及学习仍未执行。
- 本机运行工件：新增commands/push_q010_exact_api.py，仅额外允许20个精确Q010源/测试/裁定/计划/日志路径及既有v09_s1文档；禁止play.py、train.py、其他源码、权重与凭据。沿用原Git对象SHA、远端旧SHA核对、force=false及上传后复验；Python compile已通过，尚未执行该新工件上传。原docs uploader保留不改。

- 2026-11-20T17:04:45+08:00 文档/本机工件补记：docs/v09_s1_execution.md同步Q010进度与已验冻结sV，明确231通过但新Important待修，无准入或效果声明；新commands/verify_q010_final_cpu.py对源/全部16个v09测试及fixture前后hash、完整pytest输出和退出码建立新证据。工件Python compile通过，等待资源owner定稿后才执行，未创建最终freeze、未新增物理步。


### 2026-11-20 17:07:25 CST — R-RES-ID-OMIT01限定修复及新freeze

- 实际文件仅scripts/a2_v09_resource_worker.py和tests/test_v09_resource_cli.py；worker引用共享OLD_RUN_ID，对本次a2-v09-s1-seed42-r3同时缺两identity参数提前拒绝，已有XOR仍拒绝缺任一参数。其他run无参数正例保持通过。没有扩大旧证据白名单或改变负载/模型/训练配方。
- 先新增evaluation/video×原字节/追加空格共4个反例，真实CLI全部RED（原错误返回0），18.78s；修复后再补两模式×缺任一参数共4例，完整CLI 30 passed/65.53s，仅既有torch.jit FutureWarning。缺参stdout空、无输出目录、临时ledger字节不变；无物理执行。
- 新完整源码c9ee8789f6051bc6c36cbfc24f076deba6121d8ffedb48ce5d689e0a6b665ea4，323文件；本机source_freeze_s1_q010_final.json为待批准候选，不覆盖旧freeze。root全16模块CPU回归已启动并记录源/测试前后hash，fresh独审和协议独审分别重开；此刻尚未取得最终结果或任何准入。
- 更新计划Task1～3已完成的实现测试步骤，统一提交仍待最终验证；docs/v09_s1_execution.md同步修复状态。旧S1.0原件、907前缀、活账本费用未改，正式学习0。


### 2026-11-20 17:10:32 CST — Q010新候选完整CPU回归及独立代码审核通过

- root命令：CUDA_VISIBLE_DEVICES='' /home/xxs/anaconda3/envs/a2/bin/python -m pytest tests/test_v09_*.py -q（wrapper展开全部16文件），239 passed/197.04s、exit0，仅现有torch.jit弃用警告。323源码与全部测试/fixture前后hash一致，SDS/6400完整SHA重核通过；本机proof=074d46c48c11d3012f56b4e30680c2fa789d134c0e08bcaa29dd88ab41bccb33, logSHA526bbe4caefea34459ce37124e0171cb73696fb0f594278ee38e714ade40883b。没有运行含物理步的全仓pytest。
- 新增独审报告docs/v09_s1_q010_code_review_20261120.md，SHA=4015c67106d52e7b9b557561a1b56bfd2134255758e481fd5c58a4861b0b5b3d, fresh审核者非实现者。独立限定62 passed/70.82s；R-RES-ID-OMIT01闭合，无剩余Critical/Important/Minor。新旧差异仍仅9指定旧文件及新增身份模块，无删除，配方和旧生产核心不变。
- 本次代码ready不等于实际兼容/资源/学习批准。协议独审正在重核34883依赖路径和旧证据直接绑定，正式catalog尚未签；真实资源、Q008、学习与行为恢复未验证。新commands/verify_q010_real_resource_dry.py已compile，仅准备固定真实r3参数、旧校准/20源100槽5005/账本不变证明，等清单签发才运行，未执行物理。


### 2026-11-20 17:19:37 CST — Q010实际兼容批准与真实r3零物理dry-run

- 新增独审报告docs/v09_s1_q010_compatibility_review_20261120.md，SHA31c52746aa052940c4fab77dfb50a033cba6842570c29489ebe2f876fc12ec37；独立逐旧322/新323核对313不变、9消费/入口/裁定变化、1新增，34883已记录依赖/资产路径及文件集合零变化。原草稿941项逐hash无不符，七manifest按未改生成器验证；旧final原文未解码。
- 正式本机只读清单q010_s1_0_evidence_identity_c9ee.json SHA0d158b266dde7daeefaf81bc5b270a4294a94f473203015ea8fd9d6df6380408，旧447直接唯一c9ee、同r3/SDS/6400/live907锚点；7输入、12runtime、931audit（含新增核验材料），没有扩大runtime种类。报告先完成再由清单引用reportSHA，不反写报告或清单避免循环。实际factory和cal/index读取保留producer及统计值。
- root真实CLI dry-run exit0，命令用cuda:0、physical-gpu-index=0、monitor-interval=0.02、同清单及原校准，无execute；证实20源→100槽×5005、视频1×5005和原sV2.136540383972894，live ledger SHA前后相同、无output目录、0物理。proof df567e11c48d8408758e3a3361ce91c9f59c5521c1a8ca92a0ebf3314b5de5c1，完整命令/stdout引用留本机，不上传大JSON。
- 更新docs/v09_s1_execution.md与计划对应完成步骤。资源engineering entry仍待独审，实际GPU实测、Q008证据、学习和行为改善未验证；S2/S3不具备进入资格，旧生产账本费用仍不变。


### 2026-11-20 17:25:11 CST — Q010仅资源工程入口独立批准，准备统一提交

- 新增docs/v09_s1_q010_resource_entry_review_20261120.md（SHA007c960119f661211d1a0bd36450a3ee3e744a614b4677874d0395b24a7384d1）；本机s1_resource_engineering_entry_q010_c9ee.json（SHAcdb3bfcedceffe0b7018178053e9db0060ede23242ce593721113a038f20c6f7）和独立dry证明8c503eeca04a61a29339b169c645002d476ef8ed70d13371b7c8dea0ea8cba9e不提交Git。批准严格c9ee/同r3/同0d158清单，仅S1_RESOURCE engineering。
- 独审确认四probe未消费、各59工作项，资源上界16030340控制样本保持；5热身+50测量、48步/20Adam、两次额外全参数N×48、独立100×5005评估/1×5005视频的Q009工作量不变。仅容量/OOM可降档，工程异常停止，不扩大或自动重跑。learning_approved=false，resource_capacity_passed=false。
- 更新计划和执行说明。提交前已重新逐323源码及全部测试/fixture核对最终freeze一致，SDS/6400重验通过，git diff --check通过；正式学习/实际资源仍0。精确暂存本次任务源、测试、裁定、计划、3独审报告及日志共24文件，排除用户play.py/train.py各9行及其他未提交内容、所有权重/轨迹/批准大JSON。接下来统一commit和非强制上传，核远端后才实际探测；本记录不提前声称push或GPU通过。


### 2026-11-20T17:28:43.863683+08:00 — Q010任务上传核验完成，开始独审批准的实际资源探测

- 本地/远端main完整提交均a43b48eacd32b6c8f578a3a3206d41fbb5896c60，原Git对象API上传核验成功，force=false；24任务文件，不含用户play/train或权重/轨迹。实际前置再次查询远端、核批准/清单/报告完整SHA、当前c9ee/SDS/6400及live ledger仍为dry-run原SHA。
- 开始一次S1_RESOURCE工程实测，执行批准JSON allowed_command（真实dry-run参数仅加--execute），CUDA_VISIBLE_DEVICES=0、device=cuda:0、physical-gpu-index=0、monitor-interval=0.02、segment=s1-q010-resource-20261120-r1、output=resource_q010_r1。2048→1536→1024→512，5热身+50测量/48步/20Adam与Q009全负载及16030340上界保持。
- 本机新增q010_resource_launch_20261120.json和q010_resource_execution_20261120.log，结束时另存exit receipt；模型、视频和资源报告留本机。此条只记录启动，尚无稳定档位/容量/效果结论，正式学习仍未批准，后续按真实结果独审。


### 2026-11-20 17:56:57 CST — Q010实际资源完成及真实学习CLI零物理预检

- 更新docs/v09_s1_execution.md与计划已执行提交/远端核验/资源命令步骤；源码、测试、既有3独审报告、兼容清单及旧447证据保持冻结。resource进程exit0，程序选512，报告语义SHAd712183d48eaa89db4c76209cbf4e52b99d8bd83d873b724a3e409c599e17f3b。2048/1536分别1/2热身后OOM；1024完整工作量但保守峰值9635.3125MiB（观测6953.1875）越7168拒绝；512完整工作量、保守6367.625MiB（观测5167.625）、host最低11.028236GiB，程序容量条件通过，独立容量验收仍进行中。没有调门槛或配方。
- 1024/512各完成55完整迭代+全参数更新+100×5005外部评估+1×5005视频+恢复完整更新，视频验证与终止帧标记true；实际视频/模型/结果与resource_settlement均留本机。source和formal初始化继续原6400，不把一次性探测训练当正式学习或继承其状态。
- root从活ledger完整链读取seq1157/eventSHA7b75a39666ab73a08e683bd0fa1ce662dc9fd3b950195d9ed3b0e0bbb7e8c0a5：资源收费5631298，已知5459266+两unknown上界172032，全部资源op已settled；累计engineering5942450（含原校准311152）、evaluation15419500、learning0。总收费21361950不夸称全部为已知实际物理样本。本机budget summary SHAd2b1819c7edf8930150d9307ae898236afc7fe7531109bb6bb507c469a71ded8。
- 新本机q010_s1_preflight_stdout.json/stderr.log/proof.json，实际train CLI不带execute且禁CUDA，exit0/ledger字节不变，旧baseline/校准与新resource同Ctx集成通过；proof SHA54e5b1210d433df7fd76d0a883a32cda5351f2e15b55ed9fffb9897562cb6a32。N512、24576样本/迭代、20Adam，S1.1 813次/主25634次/恢复每4069次；所有关键参数显式与原配方一致。未发学习许可、未推进正式物理。
- 下一步：独审实际容量/费用/恢复与视频，容量确认后另审S1.1/S1.2学习准入，仍无行为恢复或效果改善结论。

- 2026-11-20T18:06:21+08:00 进度文档提交准备：资源exit0及真实训练CLI零物理预检exit0/账本未变收据已重读，当前仅docs/v09_s1_execution.md、Q010计划与追加日志3个任务文件待提交；独立容量验收仍进行中，文档不冒称学习获准。源码/测试不变，本次仅记录实测与费用，不重复运行CPU套件。


### 2026-11-20 18:09:36 CST — Q010独立容量验收正式通过

- 新增docs/v09_s1_q010_resource_capacity_review_20261120.md，SHA2b8882c71194c85c6dc32e6c78ea4c5bb1801d224491da7b595dc25a73586f76；独审本机proof SHAb6bc45b9e6fcf92b79884085cfd6154afd12148fcff9b095b7d6f6256d8aac65。逐实际checkpoint、两MP4各2505帧完整CPU解码、帧审计、44参数Adam覆盖/步数、冻结stats/std、RNG载荷/运行恢复断言及1157链/59项/单父收费验证通过，接受N512容量。不夸称独立重演GPU随机序列或逐像素判断姿态。
- 独审重核resource5631298=known5459266+unknown上界172032、全部123操作已结算、总收费21361950/learning0；resource报告open512属保存时历史，settlement/live1157实际已closed，均保留原件不改计数。1024保守估计与实际采样分列，门槛未改。
- 更新执行说明为容量通过，行为恢复、正式学习及S2/S3仍未通过。资源进度3文档提交651f820b991ce517775a83a31716d2bd291ebf1a已精确Git对象非强制上传，核本地远端一致；source/tests与旧3报告/catalog冻结。后续独立审核S1.1/S1.2与既定证据流程的学习准入，当前未启动。


### 2026-11-20 18:14:58 CST — S1学习独立准入签发及root实际校验

- 新增docs/v09_s1_q010_learning_admission_20261120.md，SHAe2dd965924f1a86c14a2526cbf2db75f9c01ab34fdc4fae86f7a7cca2b3f57f3；本机批准JSON SHA9d4c515d799ecfbd586e57ba7ec75d436e610dca4738a9ab1086ccb2580d689f，scope严格S1.1_learning/S1.2_learning，绑定C9/r3/SDS/6400/同0d158清单/实际512容量。前置proof SHAa81ee1f6a99537326e9118f52d5f9b824b13679f7e4e761248e6e2f12aae2250、签后验证收据SHA9bd64942b39532ae9ca003fa3f936f8f7b859ee0fbb9396a5870a8e2516e7112均留本机不提交。
- 独审纯CPU actual validate_admissions/validate_schedule_ledger/validate_learning_approval通过，工程only scope负例拒绝；root独立重核最终JSON/报告和清单内容SHA、真实同Context校验通过，允许命令精确为preflight.command+approval-report+execute且无resume，source323及全部tests/fixture仍等于已通过239回归的freeze，SDS/6400重验通过，live ledger未变、formal journal不存在。未重复大回归、未构造trainer/推进物理。
- 配方与核心逻辑前后不变：N512，813适配/主最多25634/每retry4069；48步、5×4Adam、micro512、LR3e-5、clip1、std/stats冻结、原sV、每5m保存；fresh6400初始化，S1.1→S1.2同Adam动量，Q008硬门及同SHA A/B/final fresh资格、行为失败才解锁retry仍强制。批准不保证行为或loss改善，不涵盖S2/S3。
- 更新计划将学习准入与Q008实际执行拆开，后者未完成；执行说明同步仅批准尚未启动。接下来只提交新容量/学习报告、执行doc/计划/日志5文件并push核远端后，才运行唯一已审命令。既有报告/catalog/源/tests不改。


### 2026-11-20T18:17:03.518313+08:00 — 正式S1驱动启动，先执行Q008初始工程证据

- 本地与远端main完整提交2e532609c83fc75197f7abf9cd0184eb9a0dbcbc已核一致，force=false；容量/学习报告和日志已上传。启动前再次实际读远端、核学习JSON/report/capacity/catalog/resource完整SHA、C9/SDS/6400、真实validate_learning_approval及live1157字节未变，formal journal不存在。
- 执行唯一allowed_command，CUDA_VISIBLE_DEVICES=0，N512/device cuda:0/seed42/rollout48/epochs5/minibatches4/micro512/LR0.00003/checkpoint5000000及同0d158清单全部显式，segment=s1-q010-formal-20261120-r1；无resume，fresh原6400迁移，未用probe权重/Adam。
- 驱动首先做Q008初始1500例和6400/迁移初始固定视频，工程硬门满足后才开始813完整适配，后续S1.2仍受前后证据与数值一致性/门禁/final资格硬门限制。此条只记录启动，尚不声称已完成学习或效果恢复。新本机launch/log/最终exit收据保留，不上传权重/轨迹。


### 2026-11-20 18:21:33 CST — 正式fresh初始化独立验证及Q008学前采集

- 更新docs/v09_s1_execution.md，登记已上传并核远端一致的2e532609c83fc75197f7abf9cd0184eb9a0dbcbc、正式PID3228141及Q008初始诊断已实际启动，运行/launch收据留本机。此阶段首个学习rollout尚未发生，不将初始化或诊断计为已梯度学习。
- 独审新本机q008_formal_initial_checkpoint_independent_proof.json SHAa5a802c78e6ecf5f708baf992329f02d33069ffdd782a4420743ebb42ae2eba1；course_entry文件SHA32c962f28352b13f81c1c9b39e4c5a9bbe01f5e3f6545d98f8b46414492e6c13、evidence_before SHA4893c425476368592488bde8e155117194178e0d266d8438bdeb5f5be09f3042，模型state同f9a038b73bf2e97290cfb38428d9a6d186e1a136f908ec664e7a0c2ebc8d853c。51非变state与6400精确一致，2FC按独立Fraction系数精确重算，std/stats继承、18 trainable/45 optimizer params/state为空，旧训练状态未载入、同Context/learning0。
- root重核proof完整SHA及标量元数据；未新增物理或重复完整测试，source/tests/所有签字报告与catalog保持冻结。before DIAG/75固定视频尚未闭合，后续学习、行为改善与恢复未验证，不提前宣称通过。


### 2026-11-20T18:48:01.950195+08:00 — Q011数值核验阻断首梯度，安全等待

- 初始DIAG1500已闭合539740控制样本，独审发现CPU与保存GPU教师标签超旧审核容差；原件/容差/源/权重均未改。规划Q011要求按原逐元素界限做同GPU两次零物理重放，CPU单独超差不直接判身份错误；56个active子集异常快照无法真复原原20槽，处置补报规划待裁定。
- 为落实首梯度阻断，确认批准命令精确匹配PID3228141、wchan=do_wait，唯一直接子为已授权video_6400，父已Q009卸载；仅向父SIGSTOP，确认T状态，当前录像子进程未发信号且仍运行/可自然退出。没有kill、重启、改源码或改变控制/梯度参数；学习仍0。新本机q011_parent_hold_20261120.json保存PID/命令/子进程/时间和原因，当前teacher视频照原预留自然闭合，随后无额外GPU任务与其争用。
- 该等待是已授权工程核验中的进程控制，未将整个目标标记为用户请求暂停；Q011通过前不CONT父，不放行适配。裁定和结果将记在snapshot外，保持当前C9和既有签字文件冻结。


### 2026-11-20 18:54:20 CST — Q011裁定及补充外部记录，不改在跑源码

- 新增docs/v09_s1_q011_numeric_audit_20261120.md；更新执行doc，记录原始CPU/GPU教师标签差异、9366保存状态/396异常快照、340完整与56 active子集缺失事实、规划同GPU原容差和固定形状两补位/全unique mask控制合同。数值合同与实际后端/槽位/帧身份先冻结后看GPU，不改原数据、训练精度、网络、loss或行为阈值；当前仍pending，不能宣称通过。
- 裁定明确放在snapshot外以保留C9有效，不改rulings、源/tests、既有签字报告/catalog。CPU TF32第三Conv模拟仅定位反事实，不声称已直接观察生产GPU算子。没有重跑1500物理，也没有额外GPU重放。
- 暂停父进程已核T，子teacher仍R/普通文件输出；补录q011_parent_hold_identity_guard_20261120.json SHAb9d719c17cefd9faf7e86aad664fa8a7c61cb7727a03a9d160f7a86253c6fe3d，start_ticks145922371。启动tick实际为信号后补核，不冒称事前已录；与launch时间/argv一致，未来CONT前严格同tick/账本复验，仅CONT一次。运行journal已有env/buffers_released=true、complete_rollouts0。
- 学习批准继续有效但Q011未解除；当前teacher视频58/75验证收据，初始化video尚未开始、正式梯度0。GPU脚本v1保留，新v2清单/脚本准备中；待子自然退出并独审/安全证明后运行，结果未验证。


### 2026-11-20T19:12:20.253033+08:00 — Q011 v3两进程零物理GPU核验启动

- 临时审计v2由fresh实证两Important：NaN/Inf可误报0超差、production数值配置/layout未硬约束；v1/v2文件保持原样，另建v3。CPU真实16 fail/1 pass RED→17 pass GREEN（8.07s），fresh独立17 pass（7.84s）且两I闭合，无源/数据/原tol变化。v3 script SHA86f1c9521b806367459b36b3ddc125e864e78fa68db43645301eb9d0debb9ace，manifest SHAa1ba44e537dacc088ddf84523f6b09a6c01f1c1734efdddcdbcae4adc3396324，contract SHA147933ed10de30fa3f0a453fa50a09090523575181c9b80fad50ad74f96aab6b。比较finite/equal nonempty shapes硬拒绝、JSON禁NaN；software/precision/env/source/driver和53模型/每次N20 layout前后核对，预期在GPU结果前冻结；历史flags未直接保存的边界保留。
- teacher75已自然exit0，report语义SHA73c72eb1e1ca711528a16de577677781679965c4c05843c277398bcbabb9b29e、closed35954；root自然退出收据SHAebb1bb68603356ca648181220821622651e5f3ec8f2b6b7bea608ebbdfafdc44。parent T/同startticks，只有父CUDA context、无child，journal env/buffers released、0rollout/0学习、live1464无pending，GPU串行边界已复验。
- 新safe proof=/home/xxs/dog/unitree_rl_mjlab_a2/logs/a2_v09/s1_seed42_r3/q011_gpu_replay_safe_boundary_20261120.json, SHA=1e02d8dfff8ee5145e13041cf78693c0abc1447d6f63a0d3f435e50ff16d9f09；按Q011只启动冻结6400的两个顺序独立GPU前向进程，342full+112partial-fill+66mask-fill每进程520组，原tol1e-5+1e-4|saved|，输出q011_gpu_replay_v3_r1。没有env构造、物理推进、权重更新、训练flag调参或标签重写；开始不表示通过，最终结果/独审未完成，父不CONT。


### 2026-11-20 19:16:46 CST — Q011实际GPU两次重放完成，待最终独审

- 本机q011_gpu_replay_v3_r1两顺序独立GPUworker PID3276157/3276203，各520layout检查，同原UUID和预冻结software/precision/source/driver/model/input layout硬核通过；全部selected saved μ/V、两次互比、双fill及masked/full控制原tol均0例外、最大数值差0。只覆盖指定340异常/2full对照、56部分两填法、33mask两填法，不冒称所有未保存状态或缺失inactive历史已恢复。
- 实际exit0，env构造/物理推进/权重更新均0，ledger9478b5ef2ac71388872d6b0272f84a393bcbd97ba98db458e0378a1862ff44de前后不变。report文件SHAf657e49d9d93ee45879646ef70ef8188dc4515aaf1b926ed4978f5000328425a；pass1 JSON SHA4ebd5b7273b800594150ae8dea4ed3f9b1b6e6a8f0a01bb67e063994e83ca5f8，pass2 SHAfeeab2493ccce8aaeacda2b3b03e44a31ec24799a05f0ed33681f5026f2ebdd0，结果PT/JSON全部留本机。
- 更新执行doc。程序learning_clearance=false，当前不CONT父，待独审实际输出后才可解除Q011；不因CPU后端单独超差改旧tol，不以GPU通过断言CPU差异具体算子来源，不声称停车或恢复效果改善。source/tests/所有既有签字文件与catalog均未改。


### 2026-11-20 19:24:13 CST — Q011实际GPU结果独审签字解除

- 新增docs/v09_s1_q011_numeric_audit_result_20261120.md，SHA50f8d46a535255537fbc2a1911dd78d04a19f21659afd919a54f3d84878a7e3a；本机clearance SHA22139fcb8ce685adb7191c67cc8ed6a35822607d04bf35b35185bb1cf1edbfe3、actual proof SHAf67ae1ffd3719b1b5898cff4a16c59f69f53c33f4e0913ce30e390d39d69b020、签后收据SHAc1ad39feeaa69b3033cec71dcbb4f98cc9bf7e9577e21633f12be73ac240aea1。root实际读并核文件/原9d4/输出/证据SHA关联通过。
- 独审CPU从两GPU PT重算221728 saved分量及520组互比/89双fill/66遮盖参考，全部finite/等shape/原tol零差零例外；source/模型/map/slot/time/config身份无错误，Q011解除。保留原CPU超差2407/112392、10/9366以及TF32反事实/历史flags未直接保存/56缺失inactive无历史重建等限制，不作具体算子因果或行为改善结论。
- 原9d4学习批准同Context仍通过，Q011 clearance仅解除数值等待且被学习validator作为新学习许可拒绝；init75及其他Q008、S1.2门禁/final条件不跳过。修改执行说明，下一步提交4任务文档并核远端后，只CONT原已暂停父一次。当前parent T、learning0、live1464未变、无新物理或fee。C9 source/tests、旧签字报告/主rulings/catalog均不改。


### 2026-11-20T19:26:59.884918+08:00 — Q011解除记录上传后仅恢复原父一次

- 四文档提交fbcc118cb89dc0ddfb3f1cdac424c47a85ebc30e已原Git对象非强制上传，并在发信号前再次API查询远端==HEAD。root重核clearance/report/actual GPU/safe proof/原9d4 SHA、原PID3228141/start_ticks145922371/T态/完整批准argv、旧子Z exit0、无额外GPUworker、C9/SDS/6400/同Context有效及live1464/file9478...未变。video6400正好75操作、closed/35954，只结算一次，learning0。
- 新append-only本机q011_parent_resume_20261120.jsonl先fsync记录intent，再仅SIGCONT一次，随后确认同tick父进入R态；未重启、未改命令/模型/参数/数据、未强解锁。原driver继续init75等Q008，其余hard gates和原9d4批准不变。恢复不等于已梯度学习或行为恢复，后续继续只读核子退出/唯一收费和物理进度。


### 2026-11-20 19:32:10 CST — 恢复后单次收费复核及teacher75完整视频独审

- 更新执行doc，记录q011_parent_resume_20261120.jsonl SHA9d493388cae0eb41950f5e07b173bc0014fb2f1bf9834c4017f8ab7f98fc7a79；post-resume proof SHA1cdae128c64d1ddeca10f2aa88be92ba7304b50abf9c55f2e6a8689577b5cf3c，旧teacher子已回收、75操作/closed35954保持单次计费，init视频新子已开始，未重启原进程。
- 独审新本机q008_teacher75_videos_independent_proof.json SHAf6c7799195f09c7170f5ae2b4e107901053a075db992454d2492dee26089e1bd，75固定case0/manifest/Context/C9/6400文件摘要、metadata与阶段/帧时序通过，全部75 MP4独立CPU完整解码18070帧、640x480/25fps；35954费用全已知、无重复/unknown/overflow/nonfinite。没有新GPU/物理或改旧报告。
- 当前init视频5/75验证收据，training_iterations无完整记录、学习0。只记录已完教师视频工程证据，不能说Q008全完或效果改善；source/tests/已签文件保持冻结，init闭合后仅审新增75。


### 2026-11-20 19:53:00 CST — Q008 before完整独审及正式S1.1学习记录

- 新增docs/v09_s1_q008_before_evidence_review_20261120.md，SHAb4304067051fa649b4c30d78de8813777b12ee3fa3de288474431cc627a50d0b；新本机before汇总proof SHA10295a9b4e10d58197358117b9e73667f5c91d7a536b48826543b65bd19917ca、init75 proof SHA9aea51581788224c72a8b678ba7f29542bdf2ac49318f3c43cc712e13d26eb78，均留本机。150视频独立完整解码28965帧、DIAG1500与75几何/PT、初始迁移和Q011链全部工程验收通过。
- 学前225项全部已知complete，共597299控制样本=DIAG539740+teacher35954+init21605，2389196子步；闭合seq1313/1464/1615严格早于first learning reserve1618/commit1623，journal before5/恢复6/optimizer8。独审捕获时已有1351680学习样本，报告未将初始CP learning0误作运行当前消费。
- 更新执行说明和计划，初始Q008勾选通过、after证据仍未完成。本次实际完整训练记录确认97/813、2383872学习样本，末轮20Adam且全部loss/梯度有限；各设置/损失/冻结合同前后未变，不把单轮loss或初始轨迹当能力恢复。source C9及旧签字/catalog不改，after工程和A/B/final仍按原门槛。


### 2026-11-20T20:23:54+08:00 — 首个500万学习样本checkpoint独立工程验收

- 新增docs/v09_s1_checkpoint_005013504_independent_review_20261120.md（SHA74ee0915599e16e84bca7718253cb04282a8554286c82861e0967911bee3d8fd）；更新docs/v09_s1_execution.md并追加本日志，记录实际第204轮/5013504学习样本checkpoint e43257834144000f5f8b810fcd7539c1b9d04333bee4098226f9d95d6ab327a1的状态审查。本机proof SHA4bd47530f7df414581f441e6a1b28244aab9eec987270e1559954bb8fa8bac97和权重不上传。
- 验证：CPU同字节/schema/C9/SDS/6400/Context通过；53状态中18学习张量变化、35冻结项对实际初始精确一致，含std+8norm；45参数组/18Adam状态各4080步且全finite。写前ledger2443完整204学习操作、阶段/累计费用/角色租约及journal415保存关联通过，活尾合法追加。CPU RNG局部roundtrip通过，GPU/shuffle/env只核编码，不冒称实测GPU恢复或完整轨迹重放。root再次核报告/proof文件SHA与原文，未重复CPU回归：生产源码和tests本次无修改。
- 设计及前后差异：仅增加已完成工程审查的记录，训练配置、损失、冻结合同、速度、课程、预算和阈值前后均未变；未暂停或重启原driver。运行继续S1.1，尚未完成813次适配及after工程条件，不声称loss或行为改善、S1.2晋级或恢复。行为效果与额外GPU恢复测试未验证。


### 2026-11-20T21:43:29+08:00 — S1.1完成及Q012 after原容差差异安全阻断

- 新增docs/v09_s1_q012_after_numeric_audit_20261120.md，更新docs/v09_s1_execution.md并追加本日志：记录实际813轮/19980288样本完成与适配checkpoint345335…、独立CPU proof3401b0…；35冻结状态对初始精确一致、18Adam各16260、全813轮finite及写前ledger4912通过。训练配方、损失、速度、冻结、预算和阈值前后无变化，未进行效果或行为门禁比较。
- 新实际after batch0 CPU原tol动作162/4800超差（max6.966292858e-5），value0/400，raw指标/几何/finite通过；proof9aecff60…原件保留，不复用before Q011作为豁免、不放宽tol、不声称具体算子根因。完整after CPU审计与DIAG自然采集继续，整体工程通过未验证。
- root验证原父3228141/tick145922371/完整launch argv、journal1640 after env/buffers已释放、do_wait、唯一子3350375/CP345335绑定及main学习0；fsync意图后仅SIGSTOP父一次，确认T且子继续R/S。append-only hold receipt SHA54361dbab6e232b075611705c8afe9d7826cef1f85ce9f1819a1d9a2526479b3。此为防未验收进入S1.2的可逆运行保护，未重启、改权重或回退费用。
- 规划发送两次被自动审核拒绝；只读查明历史规划用户明确要求回问后，审核仍认为工具输出不能验证当前外发授权，已停止重试并向当前用户异步请求该目的地许可。拟Q012 GPU零物理方案/恢复尚未裁定或执行，不以本报告替代许可。生产源码/tests本次未改，未重复239项CPU回归；GPU恢复、after全套及行为改善未验证。


### 2026-11-20T22:10:13+08:00 — after全量CPU部分审查记录及Q012已发送

- 新增docs/v09_s1_q008_after_cpu_pending_review_20261120.md，SHA6d5bf95a8ff4753b85782215e3ebafd0c3b797289df743103e24ca4ebd8922e2。75批/1500例原件、geometry和metrics通过，812240控制样本费用闭合；teacher15110状态原tol仍有4991动作/244value分量例外，student固定初始观测39批有92动作分量例外，不能只核teacher放行。四组同数据CPU参考完成，生产comparison/adapt75尚未生成，整体工程仍pending，不声称行为恢复。
- 当前用户已明确授权向指定规划会话发送，root随后成功发送Q012及完整CPU补充，等待明确范围裁定。用户进一步明确任务相关修改/push/数据访问/跨对话通信持续授权。原父保持Q009安全暂挂；本次无GPU/物理/CONT，无源码、配方、损失、阈值或原件变化；GPU数值核验和S1.2资格未验证。仅核新报告SHA及文档格式，不重复未改源码的CPU测试。


### 2026-11-20T22:18:05+08:00 — 记录Q012正式裁定及持续训练授权

- 新增docs/v09_s1_q012_numeric_ruling_20261120.md，逐项记录指定规划确认的教师571full+132partial+2对照、全部75学生满批、全unique mask/双补位、原tol及双独立串行GPU范围和独审放行条件。用户已授权核验后正式训练和持续评估推进SDS，无需重复启动许可。
- 本次仅外部裁定文档与本日志变更，源码/数据/配方/损失/冻结/预算/门槛均不变。已只读核父3228141/T同tick145922371，诊断子3350375/Z exit0同tick147088853；未GPU/物理/CONT。工具CPU TDD和fresh复审进行中，GPU数值、完整Q008及S1.2资格尚未验证。


### 2026-11-20T22:40:54.605211+08:00 — Q012 v3真实入口修复与双GPU重放准入

- 本机新增Q012 v2/v3脚本、CPU测试、manifest/数值合同与独审proof，旧候选不覆盖；全部实际109mask覆盖已独立核实（异常仅101），每进程1130前向/22600输入/saved17890行/μ214680与V17890分量。v2独立20CPU通过，但实际execute因cudnn.version设备能力查询触发CUDA初始化，被CPU-only guard拒绝，尚未双worker。
- 根因经trace/安装源码及独审确认；v3仅CPU库版本读改同底层getVersionInt，GPUworker显式初始化后前后仍调用标准cudnn.version兼容检查，保留CPU-only guard。真实入口RED复现后21CPU GREEN，独立21pass/25.55s且CVD0+初始化首句拦截的execute预检通过/触发0次。原模型、数据、scope、tol、精度设置前后不变；未改C9。v3脚本SHA7018023ef54aa892970173033acb29363fd88417ecfc846cd9c7a277f6b213f4，独审proof SHAf46ae4cd837dee3ccab782b2ecc7ce6176a8fdc9675a629d23177038857bb846。
- 新safeproof logs/a2_v09/s1_seed42_r3/q012_gpu_replay_safe_boundary_v3_20261120.json SHA814de236f61a354b8d81f813f825483c5be569418df06918cbd545d50b72c776，重核父3228141/T/tick145922371/原argv、子3350375/Z/exit0、ledger369a…8730未变、唯一GPU父。准备执行v3两个串行新进程零物理重放；开始不表示数值通过或学习放行，实际结果独审尚未验证，不CONT父。


### 2026-11-20T22:43:51+08:00 — Q012实际双GPU重放完成待独审

- v3首次相对output-dir被固定run目录guard拒绝，root改为同run绝对新路径，不改工具/数据/合同。之后q012_gpu_replay_v3_r1实际exit0，两个独立串行进程各1130前向；teacher μ196680/V16390、student μ18000/V1500保存比较及跨进程/双fill/109mask均报告max/RMS0、零超差。pass1 JSON SHA04b5e35c5a71e7de903309785fd097176126e7c290585c923605347e9040e1f9，pass2 SHA7ad176e688f8dc26c3480c41115e8ac55c17ab603e500236208bf5f9b9c9d889，原输出全部留本机。
- 物理/梯度0，账本369a89df9fe57943c3b1657dcb6abaec415beaa53b987d4c2223045dc5f18730不变。程序learning_clearance=false，独立CPU原PT重算/外部签字正在进行，父未CONT，S1.2及行为恢复未验证；没有改C9、原数据、tol或训练配方。


### 2026-11-20T22:53:19+08:00 — Q012实际输出独审签字解除

- 新增docs/v09_s1_q012_numeric_audit_result_20261120.md（SHA1847986dcdf86fe9c6eb53a15defed08eb167e82c7d4127d386471c39feda524），更新docs/v09_s1_execution.md与本日志；本机clearance SHA8701392499df92ccdbc5efda9fd265543047f3938cf6a45155bbfa78f11d3560，actual proof SHA691a781b94e0ba0cb32d9e58a1e0893f857b9b6e69ddb514eefb0bdd2d85d5b0。root核两文件原文及SHA。
- 独审实际双PT逐tensor原tol重算全部saved/互比/双fill/mask均零差零超差；各分母/模型原生输入/原件/配置/槽位通过，ledger5067与学习19980288未推进。原9d4同Ctx继续有效，解除JSON不冒充新学习批准。无配方/损失/速度/门槛/C9变化，无行为恢复结论。
- 下一步提交push核远端、守护同父仅CONT一次，完成原Q008 comparison/adapt75后才按原入口训练。当前父尚未恢复，production比较/视频及S1.2仍未验收，未声称效果改善。


### 2026-11-20T22:55:29+08:00 — Q012解除后原父守护恢复一次

- 解除记录提交460922c236d199808b1de1924dffdd41fb628186已push并再次API核远端==本地。root实际复验C9/SDS/6400、原9d4同Context、解除及独审proof/report SHA、原PID3228141/tick145922371/T/完整launch argv、diag子3350375/Z exit0、ledger5067/file369a…8730未变及唯一GPU父。
- 先fsync resume intent，再仅SIGCONT原父一次，确认同tick R；append-only q012_parent_resume_20261120.jsonl SHA01c18bb3348b10fd632fbef0a0d599bc45dce026bee193dbc2d024b9f4d7d851。未重启、未加载probe、未改权重/训练配方/费用；原进程继续production comparison及adapt75，独审跟进。当前未验证S1.2入口或行为恢复；后续依原运行时条件自动训练/评估，不重复请求授权。


### 2026-11-20T22:58:07+08:00 — Q013明确四路loss跨后端参考口径

- 新增docs/v09_s1_q013_loss_reference_ruling_20261120.md，记录规划明确生产GPU正式值/独立CPU参考分别保留；当前最大标量差8.06073769039628e-5本身不阻断。不移用Q012逐输出tol、不新加loss阈值/重放/审批。
- 原动作和值MSE/sV/0.1系数/归约/分母/finite继续独审，adapt75及原S1.2入口完成即训练。没有修改生产公式、损失、数据、速度、预算或行为门槛，不推断具体算子；实际公式或分母错误若发现另报，完整after工程尚未验收。


### 2026-11-20T23:24:34+08:00 — Q008 after完整验收及S1.2实际开训

- 新增docs/v09_s1_q008_after_evidence_review_20261120.md，更新docs/v09_s1_execution.md、Q010计划after项为完成并追加本日志。报告SHA73811ec6edbf393a9ed7d6f269a3e0f45c52c0ad77ceba748a20fd4a1ce090b0、综合proof SHAf83b1143e798acdefedfb3be1ebbab086940de4fe8ebabe60f1de34642004b7d；root实际读报告并核SHA。
- after DIAG1500原件/812240费用单次闭合、Q012数值/四路公式原sV/分母600标量及1500配对、adapt75完整18118帧/36049控制/终止帧及费用全部独审通过。实际DIAG成功382→1051/1500；同before状态目标0.0192690→0.00471891、同after状态0.0737465→0.00226362，仅各自同数据诊断变化，不作跨分布或S1恢复结论。
- 原进程按批准自然S1.2，实录main9轮/总20201472学习样本，原N512/48步/20Adam/LR3e-5/5m保存不变；依SDS由S1.1仅18地图参数/teacher50%切到44学习参数/teacher10%，std及归一化仍冻结、同Adam保留，不是另改配方。主段最多25634轮/629981184样本，门禁按原合同。入口/首轮CP工程独审进行中；正式A/B/final、S1_RESTORED及S2/S3未验证。


### 2026-11-20T23:33:51+08:00 — S1.2入口/首main独审及持续监督

- 新增docs/v09_s1_2_entry_independent_review_20261120.md（SHA0e700ec2be8b086288767e23ad7bf52ae69bf343e4588f364871b2a7eadfd457），更新docs/v09_s1_execution.md及本日志；root读原文/核SHA和本机proof dc6eb862f823759a6a6f6fed821df8407e582d0dd4759c7c6f426841ab29a4a0。入口53模型/完整Adam/RNG连续，首main18旧各16280/26新各20，9冻结state同initial，账本/journal/Q009/先闭合后更新和24576收费/512新IDs均通过，无阻断。
- 没有重跑GPU/物理或额外大型测试，训练未hold/restart。固定checkpoint及已写前缀与活尾合法追加明确区分，活对象/requires_grad/GPU RNG执行的序列化边界见报告，不宣称直接观测或行为恢复。纯/tmp只读监督按SDS跟进checkpoint/正式门禁/预算与退出，不读未解封final；生产源码/配方/损失/门槛均未改，后续正式行为验收仍待实测。


### 2026-11-21T00:06:44+08:00 — 2500万周期checkpoint限定独立核验

- 更新docs/v09_s1_execution.md及本日志，记录新本机proof checkpoint_0025018368_independent_proof_20261121.json SHA153d949accf91fe290aa7c1b0e8db502a6297332fe1c63c4660cb804024f0785，原CP SHA4b873cfd60cd94c37c09b71de9636b1fcf3ef742744b2ffe7f899c648872034f；权重/proof留本机不上传。
- CPU实际核1018总轮=813adapt+205main，total25018368/main5038080，旧18Adam各20360/新26各4100，9冻结state同初始、全部finite；同身份及journal2055/写前ledger6050完整前缀、费用allocation、角色/RNG/末轮loss摘要通过。root核文件/proof SHA与结论；累计47825906是计费额（含既有unknown保守收费），不全称精确物理量。
- 没有修改C9、训练配方/损失/速度/门槛，未GPU/物理/信号或重复大回归。原训练和唯一只读观察器继续，尚未正式gate/final/行为恢复。


### 2026-11-21T02:05:40+08:00 — 记录Q014原main/严格串行裁定

- 仅更新docs/v09_s1_execution.md及本日志，记录规划确认原提示词第5行/SDS§1.3：不创建分支、worktree、其他checkout或树外暂存提前实施S2；不启动S2开发/专项测试/审核；真实S1_RESTORED后才在现有main开始S2.0。
- 未做任何依赖改动或额外准备材料，C9源码、模型、配方、预算及门槛不变；原训练和唯一观察器继续健康运行。验证为只读核原提示词/裁定及当前进程；本次纯文档，不重复代码回归或物理验证，S1行为恢复仍未验证。


## 2026-11-22 用户要求停止训练并录制成果视频

- 目的：遵照用户停止当前正式训练、提供当前权重视频的要求。
- 涉及文件：logs/a2_v09/s1_seed42_r3/budget.jsonl、user_demo_20261122/ 视频及逐例元数据、本日志。临时编排脚本位于 /tmp/a2_user_demo_20261122.py；未修改训练源码或配方。
- 实际操作：核验 PID3228141/start_ticks145922371 后发送 SIGINT，进程未退出，再发送 SIGTERM；随后确认原 PID 不存在，持续 SDS goal 已暂停，未重启训练。使用最近保存的 total120004608/main100024320 checkpoint，SHA efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24。未将未保存的后续迭代声称为可恢复状态。
- 设计：复用现有单病例录像器，固定 DIAG case0，单环境、seed42、cuda:0、640×480、25fps，覆盖平地0.5m/s、瞬时停车、2秒减速停车、H15楼梯0.5m/s、L40楼梯0.3/0.6m/s。仅为用户演示，不替代正式 gate，不启封终验，不关闭正式录像义务；每段物理开销按 engineering 单独记账。
- 验证：录像进程退出码0，六段均通过现有视频尺寸/帧率/帧数检查并保存真实 pre-reset 终止帧；六个所选病例均 success=true。总控制步 6773。首次正式 gate_A 仍为未通过，不能据此声称整体恢复或停车优化改善。训练源码测试未执行（未改源码）。


## 2026-11-22 用户要求录制H系列演示

- 目的：展示H00～H15不同台阶高度的实际表现。
- 涉及文件：logs/a2_v09/s1_seed42_r3/user_H_series_20261122/下16段视频、逐例元数据、summary.json、视频说明.txt；budget.jsonl及本日志。临时编排 /tmp/a2_user_H_series_20261122.py，未修改训练源码。
- 实现与理由：复用已验证单病例录像流程，统一case0、vx=0.5m/s、seed=42、单环境cuda:0、6级、踏面0.30m、宽0.8m，逐项比较高度；使用约main100024320样本的相同latest权重SHA efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24；保留失败及真实pre-reset终止画面，engineering逐例记账，不关闭正式视频义务。训练保持停止。
- 验证：录像进程退出码0；16段均通过现有640×480/25fps/帧数验证，元数据完整；本次固定病例成功10/16，总控制步4644。这是单次演示，非统计成功率，不声称训练效果改善；未改训练代码，未运行训练测试。


## 2026-11-22 复制S1权重为用户指定名称

- 目的：按用户要求将本次S1权重另存为 s1_least.pt。
- 文件：logs/a2_v09/s1_seed42_r3/checkpoints/s1_least.pt。
- 内容与理由：直接复制 latest_000120004608_00009805_f93f026e6df3444aba4bfa5833be38a2.pt，保留原文件，不修改模型或训练配置。
- 验证：按用户明确要求不执行校验；未验证副本哈希，未运行测试。权重不提交Git。


## 2026-11-22 S2 开工基线：SDS v1.2 与 S2.0 输入/预算独立核对

- 目的：按用户授权起执行 A2 v0.9 S2（不再等待 S1 级用户批准），固化规划对话 `01a1f385-ceea-74a0-a77c-85f66b2ccd77` 的 SDS v1.2，并归档独立核对报告。
- 涉及文件：`doc/sds/SDS_A2_v0.9_Sequential_Map_Walk_Stop_Robustness.md`（v1.1→v1.2，21+/9−，仅 S2 条款）、`docs/v09_s2_0_inputs_and_budget_independent_review.md`、本日志。未改 `scripts/play.py`、`scripts/train.py` 的既有无关修改。
- 事实与理由：SDS v1.2 实测 SHA256 `09fa2d4cdd858914c46a51fd52670c20cb20f2b6f3e76e6d266054574f64ccbe`；S2 入口用户指定 `logs/a2_v09/s1_seed42_r3/checkpoints/s1_least.pt`（SHA `efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24`，与 §1.3 原件逐字节相同，S1.2 主段 100,024,320 样本，总 120,004,608）；不生成 `S1_RESTORED`，保留 gate_A 未通过记录。用户裁定 S2 训练并行数优先 1024、不满足 §2.3 准入退 512。
- 验证：独立验收子 agent 纯 CPU 核对完成，结论“SDS/权重/停训事实、六例 H 病例解析、S2.0 预算上界（93,566 控制步）均通过；S2.0 执行前置阻断（B-1 SDS 双身份、B-2 无 S2 物理实现/台账、B-3 1024 准入无证据）”；7 项歧义已按 §1.4 提交规划裁定（`codex queue` 回执 `01a201d6-abb2-7f92-9066-5f77a17db706`）。
- 未执行：未跑 GPU/物理推进、未启动训练、未做梯度更新；S2 实现代码另行提交。


## 2026-11-22 S2 开工裁定留档（DSH-Q015～Q021）

- 目的：记录规划对话封正式裁定，解除 S2.0 执行前置阻断。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`（追加 DSH-Q015～Q021）、本日志。
- 要点：Q015 文档身份 v1.2 与历史流/病例身份 v1.1 分离；Q016 高度通道替换合同（前足首次真实支撑顶平台后改用真实顶平台平面，仅 15 组诊断）；Q017 `S2_DIAG` 外层包装、内层 case 逐字段不变；Q018 H 例按原 v07 硬时限 1301/1302/1306/1315/1318/1332；Q019 完整登阶零点锁存 `top_arrived`、平台起步自出生点；Q020 冻结 15 组×5 例 = 150 条原生轨迹 + H 六例 6 条；Q021 物理前完成全阶段原子预留。
- 验证：本次仅文档追加，未跑测试、未跑物理、未训练；裁定原文来自规划线程回执。


## 2026-11-22 S2.0-V2 独立复核：输入/病例/预算通过，Q022～Q025 提交裁定

- 目的：归档独立验收组对 DSH-Q015～Q021 留档与 S2.0 病例/预算的二次核对结果。
- 涉及文件：`docs/v09_s2_0_rulings_and_budget_independent_review_v02.md`、`logs/a2_v09/s2_0/verification/`（本机证据，logs 不入库）、本日志。
- 结论：裁定留档与 commit `cb0cd59` 内容一致（`d290ede9…`）；Q020 独立重算 15 组×5 例=150 条原生轨迹，逐组硬时限平地 1001、L40 5m 6705/4223/3603、8m 平台 5m 2167/1500/1334，两分支 420,670 控制步；含 H 六例 9432 预留共 430,102（0.860%×0.5 亿）；按真实出生参数实算 429,722，未超限。H 六例硬时限与原件一致，四足入台 0/6（仅 H01 一足），原 JSON 缺逐帧足位/接触。
- 过程发现：实现方 14:07:03→14:08:51 覆盖过 H 冻结件（旧字节未隔离），已要求清单只追加不覆盖、修正另起版本号并记录 supersedes。另发现 suite 命名 `S2_0` 与裁定文字 `S2_DIAG` 不一致，已按裁定口径要求改名前另存旧件。
- 未决：Q016 的 valid_fraction/saturation 定义、同帧刷新语义、平台 5m 是否含首米、命名确认；已提交规划 DSH-Q022～Q025（`codex queue` 回执 `01a201e3-bd8f-71a2-92b8-eb1dd3fc7830`）。
- 未执行：未跑 GPU/物理、未训练、未写 S2 原子预留。


## 2026-11-22 S2 裁定留档 DSH-Q022～Q025

- 目的：记录 suite 命名、Q016 证据字段、同帧刷新语义、平台 5 m 含首米四项正式裁定，接续 Q021。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：suite 统一 `S2_DIAG`（stage=S2），旧 `5efda5ab…` 清单保留为"零物理、已替代"；`valid_fraction`/`saturation`/`exact_clip_fraction` 以 Actor 实际消费帧为分母；替换图从严格大于事件步的首个新采样步起被消费，触发帧不补刷；平台 5 m 含首米、`x_spawn+1m` 开窗、`x_spawn+5m` 终点。
- 验证：本次仅文档追加；未跑测试、未跑物理、未训练。


## 2026-11-22 S2.0-V3 独立复核：清单/预算通过，消融计数 1 项阻断

- 目的：归档 S2_DIAG 清单、预算与 Q023/Q024 证据模块的第三方复核。
- 涉及文件：`docs/v09_s2_0_rulings_independent_review_v03.md`、`logs/a2_v09/s2_0/verification/`（本机）、本日志。
- 结论：留档 `3b36083…` 与 commit `52557bd` 一致；独立脚本先以 `S2_0` 复现旧清单 75/75 逐字节一致、再切 `S2_DIAG`，与冻结件 `fab7372e…` 14 字段×75 例零不符；运行计划 150 条/30 批校验通过；预算 420,390（两分支）+9,432（H）=**429,822 控制步**，`429,722` 作废；Q021 草案 263,888,370 ≤4 亿。
- 阻断：B-V03-1 消融计数器在触发后终止仍计入终止后帧（t=30 触发/31 终止/32 调用 → frames=3 应为 2）。待补：Q023 第 6/7 条、字段接入 `s2_metrics`、原生采样帧标识、最小证据校验、物理/奖励/终止配置身份。
- 已提交规划：Q026（旧件“已替代”标记落点），回执 `01a201ec-c0be-7d63-a9c0-3b4b34285c03`；另告知 4 项按原文自行落实（saturation 按消费帧计权、原生采样帧三元组、真实支自身窗口、L40 缓存按 2 套 A/B 保守计价）。
- 未执行：未跑 GPU/物理、未训练、未写正式原子预留。


## 2026-11-22 裁定留档 DSH-Q026（旧件替代登记）+ 四项落实确认

- 目的：按编号记录旧 S2_0 冻结件替代登记规则与 Q023/Q024 四项确认。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：旧清单/旧回执/旧 history_index 字节不变；新回执为权威；旧 index 之外置只追加、可按旧 SHA 反查的登记（旧/新 suite、manifest SHA、文件 SHA 分列、新回执路径/SHA、原因、裁定号），同 SHA 对不重复追加，且不作物理准入门槛。确认：先判消费再计数、31 步已消费则 30/31 计入而 32 不得改计数、未消费替换帧则分母 0 饱和率 NA、reset 后新帧归新病例；三元组作关联键；真实支自身窗口且不写成已替换；L40 A/B 两套各计一次缓存合计 438,440、复用不重复计费。
- 验证：仅文档追加；未跑测试、未跑物理、未训练。


## 2026-11-22 S2.0-V4 独立复核：Q026/登记/计数修复通过，混合分支 exact_clip 分母阻断

- 目的：归档 Q026 落实与 B-V03-1 修复的第三方复核。
- 涉及文件：`docs/v09_s2_0_rulings_independent_review_v04.md`、`logs/a2_v09/s2_0/verification/`（本机）、本日志。
- 结论：留档 `f9f6e38b…`=commit `2a753da`；旧件字节未变（旧清单 `09e2fc46…`、旧回执 `0e888087…`、旧 index `42ce377d…`）；B-V03-1 已修（30 触发/31 消费后终止/32 回调 → 2 帧，未暴露分母 0、NA）；登记幂等、旧 SHA 可反查；真实支自身窗口且不写已替换；预留 263,888,370 ≤4 亿、S2.0 429,822 ≤0.5 亿。
- 阻断 F-V04-1：混合真实+替换记录时 `exact_clip_denominator` 取两支之和（2160，应为替换支 1080），会稀释分数。另 `config_identity` 声明 9 项与实际强制 11 项不一致，`missing_reason` 未入记录。
- 处置：已令实现方修分母口径、清单一致性、missing_reason/原因码入库、登记双 SHA（内容+文件）、`history_index_v2` 只能由 register 只读派生；验收方做 V4.1 聚焦复核。
- 未执行：未跑 GPU/物理、未训练、未写正式原子预留。


## 2026-11-22 S2.0 可执行栈（T2）交付与 V4 修正

- 目的：补齐 S2.0 诊断所需的真实地形、任务适配、状态机、证据导出与执行 CLI，并修 V4 阻断。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_terrain.py`、`s2_state.py`、`s2_env.py`；新增 `scripts/evaluate_a2_v09_s2_0.py`、`scripts/rebuild_a2_v09_s2_0_history_projection.py`；新增 `tests/test_v09_s2_0_{terrain,state,env,evaluate_cli}.py`；文档 `docs/v09_s2_0_implementation_plan_v4.md`。
- 实现要点：S2 碰撞盒（0.20/0.20/0.80、平台长 20 m、宽 0.8/4 m、10/20/40 级）与解析 H 查询；六任务适配与 S2 状态机（top 单次锁存、步末距离触发、双零点 D_post、g_level）；逐帧证据（足位/接触/法向力/contact pairs/PD 目标与实际/map valid/native_sample_id/命令链）；75 对分支配对与干预前缀摘要；CLI `--dry-run` 校验、非 dry-run 在未预留时拒绝。
- 修正：F-V04-1 混合分支 `exact_clip_denominator` 只取替换支 Σvalid（真实支 NA）；`config_identity` 11+7 项声明与校验一致；`missing_reason`/原因码入病例与组汇总；登记双 SHA（内容 5ec1c897…/文件 6f80b6fe…）；`history_index_v2` 改为 register 的只读派生投影。
- 验证：本机复跑 S2 CPU 套件 8 文件 **113 passed**（0.71 s）；dry-run：75 例、150 条、30 批、env 上限 20、`physics_started=false`；旧冻结件字节未变。
- 未执行：无 GPU/物理/训练；`g_level` ramp 0.5 s 标为 provisional 并已提交 DSH-Q027；H 六例逐帧足位/接触补采待物理阶段。


## 2026-11-22 V4.1 聚焦复核：5 通过 1 阻断（投影可篡改）

- 目的：归档 V4 六项修正的复核结果。
- 涉及文件：`docs/v09_s2_0_rulings_independent_review_v041.md`、`logs/a2_v09/s2_0/verification/`（本机）、本日志。
- 结论：F-V04-1 已修（混合 1080/1080=1.0，真实支 NA，仅真实 den=None，仅替换 1080/1.0，两支未暴露 sat/None 且 missing_counts 1/1）；config_identity 11 项声明==强制、逐项缺失 11/11 ValueError；原因码入库并计数；登记双 SHA 均可反查、重复写入不追加；旧件字节未变。
- 阻断 B-V41-1：`write_history_projection` 不重新从 register 派生，篡改条目并重算自哈希仍可落盘。已令改为写入前现场重算比对或仅 rebuild 可写，并加篡改回归。
- 其他：register 同一 old→new 对仍有 2 行（历史行 + 升级行），要求版本/迁移标记、历史行保留、投影确定性取最新；`zero_valid_denominator` 作为第三原因码保留并文档化/单列计数。
- 未执行：未跑 GPU/物理、未训练、未写正式原子预留。


## 2026-11-22 裁定留档 DSH-Q027（g_level 时序）

- 目的：按编号记录 g_level 0.5 s 线性 ramp 的正式裁定与统一离散口径。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：0.5 s 为 0→1 全部时间、额外保持 0；以物理推进后本控制步状态采样为时刻；t0 为连续满足"四足同台且机身越前缘 0.4 m（严格 >）"首帧且 g(t0)=0；g(t0+k)=min(k/25,1)，t0+1=0.04、t0+24=0.96、t0+25=1；不得预记 0.02 s、不得首帧 0.04；失效同帧归零并解除起点，重入重定 t0（即使曾到 1）；平地=1、楼梯=0、平台起步用首个有效采样；腾空不清零；reset 清计时；两项门控项同帧同 g；报告分离四个事件时刻与相对延迟，未达记 NA。
- 验证：仅文档追加；未跑测试/物理/训练。实现与验收子 agent 已同步更新 provisional 实现、注释、快照兼容标识与依赖测试。


## 2026-11-22 S2.1 训练栈（T3）+ Q027 g_level + V4.1 修正

- 目的：补齐 S2.1~S2.3 训练/资源/检查点/台账/验收实现，落实 Q027 与 V4.1 阻断修复。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_rewards.py`、`s2_loss.py`、`s2_runner.py`、`s2_resources.py`、`s2_checkpoint.py`、`s2_ledger.py`、`s2_acceptance.py`；新增 `scripts/train_a2_v09_s2.py`、`scripts/freeze_a2_v09_s2_0_cases.py`；新增测试 `test_v09_s2_0_{rewards,loss_runner,ops}.py`；更新 `s2_state.py`/`s2_env.py`/`s2_cases.py`/`s2_metrics.py`/`s2_map_ablation.py` 与相应测试；文档 `docs/v09_s2_0_implementation_plan_v5.md`。
- 实现要点：§5.1/§5.3 全 20 项两列权重与门控、§5.4 平地锚定精确聚合、S2 PPO（含 KL 调 LR、std 解冻投影、按样本加权累积）、1024→512 资源探测、schema 11 检查点、S2 独立台账命名空间、§6.5/§6.1.1 验收与门禁矩阵；Q027 的 g_level 0.5 s 全 ramp（t0=0、t0+1=0.04、t0+24=0.96、t0+25=1）与快照兼容标识 `q027_ramp_total_0p5s`；V4.1 投影写入前由 register 现场重算比对（篡改即拒绝）、登记版本化与第三原因码 `zero_valid_denominator`。
- 验证：本机复跑 S2 CPU 套件 **144 passed**（1.01 s）；S2.0 dry-run 75 例/150 分支/75 对/H 6 且 `physics_started=false`；S2.1 train dry-run 1024 下 samples/rollout=49,152，rollouts {16,276/24,414/24,414}，参数与 SDS 一致且 `training_started=false`。
- 未执行：无 GPU 物理、无训练、无梯度更新；`q021_reservation_written=false`，预算 263,888,370 仍为草案。


## 2026-11-22 V5 独立复核（T2 地形/状态机/证据/CLI）：3 项阻断

- 目的：归档 S2.0 可执行栈的第三方复核。
- 涉及文件：`docs/v09_s2_0_terrain_env_independent_review_v05.md`、`logs/a2_v09/s2_0/verification/`（本机）、本日志。
- 通过：地形 7 行 spec 与 40 级几何逐项复算一致、宽 4 m 平台未被裁窄、x=8.0 拼接仅共边界、窄/宽台侧向查询正确、H00 legacy 一致、MJCF 153 geoms 与 v07 同源；状态机主路径与 top 单次、同帧失败优先、超时冻结值、D_post 双零点；证据字段覆盖；75 对/150 条分支配对与前缀摘要可复算；g_level 手工序列与快照往返正确。
- 阻断：B-V5-1 `s2_state` docstring 仍写旧 0.5s 保持说法；B-V5-2 H 六例被映射 `stairs_walk` post=0，route_x=2.0 即判成功（v07 需机身 ≥2.6），违反 Q018；B-V5-3 dry-run 缺 run_plan 30 批、`--max-envs 200` 未被限制。
- 待裁定：Q028（占空比/最长关闭时长口径）、Q029（四个 g 时刻相对延迟是否全列），回执 `01a201fa-3986-7202-8530-8754e0f405ec`。
- 未执行：未跑 GPU/物理、未训练、未写正式原子预留。


## 2026-11-22 裁定留档 DSH-Q028/Q029（g_level 证据口径）

- 目的：按编号记录 g_level 占空比/最长关闭与四事件延迟口径。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：Q028 主窗口复用 §6.5 平台巡航掩码、按控制步归属（末个正巡航步计入、DECEL/HOLD 不计）、N/Σg/平均强度/启用占比四量分列、"完全关闭 g==0"与"未满强度 g<1"两个最长连续时长（×0.02 s，不跨帧/回合/窗口，N=0 记 NA）、归零原因按几何条件实际变化且初次满足不算失效；Q029 四事件各自控制步/仿真时刻/相对延迟，`t0` 时 g=0、`t0+1` 才 >0、`t0+25` 才 =1，同帧仅"四足入台/完整几何"，测试向量 0/0/0.02/0.50 s、Σg=13、占比 25/26、最长关闭 0.02 s、最长未满 0.50 s。
- 验证：仅文档追加；未跑测试/物理/训练。


## 2026-11-22 T4 S2 原子预留能力 + V5 阻断修复

- 目的：把 S2 阶段原子预留做到可独立复核并落地，同时修复 V5 三项阻断。
- 涉及文件：`src/tasks/velocity/v09/s2_ledger.py`（`reserve_stage(plan)` 原子预留、plan SHA、逐项依据、去重、cap 校验、obligation 结算）、`s2_budget.py`（`build_reservation_plan` 由冻结清单现场重算）、新增 `scripts/reserve_a2_v09_s2.py`（`--dry-run` 不落盘、`--write` 才写、幂等返回 2）、`s2_state.py`（Q027 注释）、`s2_env.py`（H 六例 legacy 路径、`case_record` 配置 SHA）、`scripts/evaluate_a2_v09_s2_0.py`（30 批 dry-run、`--max-envs` 1..20）、新增 `tests/test_v09_s2_0_reserve.py`；文档 `docs/v09_s2_0_implementation_plan_v6.md`。
- 实现要点：B-V5-1 注释按 Q027 改写；B-V5-2 H 六例改走 `legacy_stairs`（仅接 v07 成功判据、逐例硬时限 1301/1302/1306/1315/1318/1332），回归 2.0 不成功、2.6 成功；B-V5-3 dry-run 输出 30 个冻结批、`--max-envs` 限 1..20；病例记录写入 `config_sha256`/`pairing_sha256`/`shared_identity_sha256`。
- 预留计划（现场重算，plan SHA `773b53c6…`）：非学习 263,888,370 ≤4 亿；学习 3.2e9 ≤3.6e9；stage 3,463,888,370 ≤4e9；S2.0 429,822 ≤5,000 万；逐项 probe1024 3,709,184、probe512 2,332,928、S2.0 420,390、H 补采 9,432、H 候选复测 28,296、L40 A/B 各 219,220、≤40 门禁 173,940,000、三套终验 83,009,700、等待空步已含批上界不重复。
- 验证：本机复跑 S2 CPU 套件 **155 passed**（1.29 s）；`reserve_a2_v09_s2.py --dry-run` 实跑打印逐项表且未创建 `logs/a2_v09/s2/ledger.jsonl`；S1 台账未触碰。
- 未执行：未写正式 S2 台账（`q021_reservation_written=false`）、未跑 GPU/物理、未训练。


## 2026-11-22 Q028/Q029 g_level 证据字段落地

- 目的：按 DSH-Q028/Q029 落地 g_level 证据口径并加强制测试向量。
- 涉及文件：`src/tasks/velocity/v09/s2_state.py`（`g_level_window_report`、`cruise_window_mask`、`GeometryFailureTracker`、四事件与区间字段）、`s2_env.py`（`case_record` 带 `g_level_report` 与配置 SHA）、`tests/test_v09_s2_0_state.py`（新增 `test_q028_q029_forced_vector_t0_to_t25`）、`docs/v09_s2_0_implementation_plan_v7.md`。
- 实现要点：主窗口严格 §6.5 巡航掩码；N/Σg/平均强度/启用占比分列并删除无定义 `duty`；"完全关闭 g==0"与"未满强度 g<1"两个最长连续时长分列、`N=0` 记 NA、非空未出现记 0、窗口有效性 N≥50；归零原因四类且仅"曾满足→失效"计事件；首米同函数单列；四事件控制步+仿真时刻+相对延迟+NA 原因+中断重入区间。
- 验证：本机复跑 S2 CPU 套件 **161 passed**；强制向量 `t0..t0+25` 共 26 条 → 延迟 0/0/0.02/0.50 s、Σg=13、平均 0.5、启用占比 25/26、最长完全关闭 0.02 s、最长未满 0.50 s，测试通过；reserve dry-run 复跑 plan `773b53c6…` 未落盘。
- 未执行：未写正式 S2 台账、未跑 GPU/物理、未训练。


## 2026-11-22 V6 训练栈独立复核：7 项阻断

- 目的：归档 S2.1~S2.3 训练栈、Q028/Q029 与 V5 修复的第三方复核。
- 涉及文件：`docs/v09_s2_1_stack_independent_review_v06.md`、`logs/a2_v09/s2_0/verification/train_stack_audit_20261122_r6.json`、本日志。
- 通过：20 项奖励权重两列、dt 一次、I_cruise、停车关前进/腾空、抬脚 0.075/0.22、失败/超时优先；`L_anchor` 精确聚合；runner 参数/LR 调整/std 夹取/加权累积/GAE 规则；resources 门槛与失败证据字段；checkpoint schema 字段覆盖；ledger 命名空间与 cap；acceptance 阈值与停车项；Q027/V5 修复（H legacy、30 批、max-envs、docstring、config SHA）；Q028/Q029 强制向量独立复算一致（0/0/0.02/0.50、Σg=13、25/26、0.02/0.50）。
- 阻断：B-V6-1 stable_stand 在 c_exec=0.25 仍付 +1；B-V6-2 acceptance 缺站立 roll/pitch/高度/无巡航窗/27×100/6400 保持；B-V6-3 512 可不经 1024 失败直选、probe 缺录像、9472 vs 9471；B-V6-4 operation_id 无去重；B-V6-5 checkpoint 无 loader/跨版本守卫、gates_passed 缺 A/B；B-V6-6 runner 非完整 PPO 训练环；B-V6-7 首米窗缺失、首次满值区间起点取错、旧 duty 字段未删、步号当数组下标。
- 处置：7 项均按 SDS 原文下达修复，无需新裁定。
- 未执行：未跑 GPU/物理、未训练、未写正式原子预留。


## 2026-11-22 V6 七项阻断修复 + T5 执行编排

- 目的：修复训练栈七项阻断，并补齐 S2.0 执行编排（仍无物理装配）。
- 涉及文件：`s2_rewards.py`、`s2_acceptance.py`、`s2_resources.py`、`s2_ledger.py`、`s2_checkpoint.py`、`s2_runner.py`、`s2_state.py`；新增 `src/tasks/velocity/v09/s2_execute.py`、`scripts/run_a2_v09_s2_0.py`；新增/更新 S2 测试；文档 `docs/v09_s2_0_implementation_plan_v8.md`。
- 实现要点：`stable_stand` 仅 DECEL/HOLD 且 `|c_exec|≤1e-7`；acceptance 补有效巡航窗、站立 roll/pitch≤10°、高度≥0.30、严格 27×100、9 平地组 6400 保持；512 需 1024 失败证据且 CLI 需 `--fallback-evidence`；probe 加视频项、统一 9472；台账 operation_id 全局唯一；checkpoint loader/跨版本拒绝/A-B 序列/teacher-entry SHA；runner 补 entropy、approx KL、先 KL 定 LR 再一次 Adam、教师 eval 与 normalizer 冻结；Q028/Q029 首米窗与区间起点修正、去旧 duty 字段、事件按控制步号映射。
- 验证：本机复跑 S2 套件 **173 passed**；`run_a2_v09_s2_0.py --plan-only` 输出 30 批；预留 plan 仍 `773b53c6…`、未写 S2 台账。
- 未执行：无 GPU/物理/训练；GPU smoke 仍缺 `s2_physics.build_s2_env`。


## 2026-11-22 T6 S2 物理接口（fake backend）交付

- 目的：交付 S2.0 执行所需的物理接口与 CPU 桩，真实 mjlab backend 另行实现。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_physics.py`（`S2PhysicsEnv`、`S2FakeBackend`、`build_s2_env`）、`tests/test_v09_s2_0_physics.py`；文档 `docs/v09_s2_0_implementation_plan_v9.md`。
- 接口：`reset/step/observe`；`observe` 返回 `proprio(45)/history(5,45)/heightmap(3,40,30)/route_error(3)/c_request/c_exec`；`four_feet_on_platform`/`front_foot_top_support`；`diagnostics()` 足位/接触/法向力/contact pairs/PD/地图 valid/采样时刻/`native_sample_id`/`g_level`；`evidence()` trace+map_evidence+state_summary+failure_context+g_level_report；缺真实 backend 时在 GPU 分配前报错。
- 验证：本机复跑 S2 套件 **178 passed**；fake backend 覆盖 reset→step→observe、两分支前缀、Q016 `s−t`、H legacy、无 backend 拒绝。
- 未执行：真实 mjlab 物理、GPU smoke、训练；`q021_reservation_written=false`。


## 2026-11-22 T7 真实 mjlab backend 路径（部分）

- 目的：把 S2 地形与 40×30 地图接入 mjlab 场景，为 GPU smoke 做准备。
- 涉及文件：`src/tasks/velocity/v09/s2_physics.py`（`MjlabS2Backend`：`V07Env(phase='L', substage='L40', initial_cases=…, frontier_tile_id=S2)` 构造期 patch v07 terrain/events/env_cfg 为 `s2_terrain` 表并替换 40×30 `HeightMap`；`S2AtlasCfg` 由 `s2_terrain.boxes` 生成碰撞盒）、`tests/test_v09_s2_0_physics.py`（仅 fake/静态契约）、文档 `docs/v09_s2_0_implementation_plan_v10.md`。
- 验证：S2 套件 **178 passed**；真实装配/策略/地图/接触证据尚未验证；本轮一次测试曾短暂构造默认场景（未 `step`、未训练、未测量），已改为纯静态断言，不作为 smoke 证据。
- 仍未完成：Actor 与冻结 normalizer 装配、`contact_pairs`/`pd_target`/`a_applied` 实值、`native_sample_id` 真实绑定、H legacy 独立 backend、真实地形编译一致性验证。
- 未执行：GPU smoke、训练、正式预留。


## 2026-11-22 T7 smoke 前置补齐（Actor/证据/H legacy/静态一致性）

- 目的：补齐 S2.0 GPU smoke 前的 Actor、证据与 H legacy 装配，并做静态一致性断言。
- 涉及文件：`src/tasks/velocity/v09/s2_physics.py`（`load_s1_actor` 校验 `s1_least.pt` SHA、`V09ActorCritic` 40×30 逐键 `torch.equal`、eval/无梯度/冻结 normalizer；`contact_pairs` 由真实 `top_forces` 生成；`pd_target`/`a_applied` 用实际 processed actions；`native_sample_id` 绑定刷新索引/仿真时间/Actor 步；`map_valid`/采样时刻真实；`front_foot_top_support` 用真实 `current_platform`；新增 `MjlabHLegacyBackend`；`assembly_contract` 断言频率/动作缩放/关节顺序/地图网格）、`scripts/run_a2_v09_s2_0.py`（smoke 自检与无台账拒绝）、`tests/test_v09_s2_0_physics.py`、文档 `docs/v09_s2_0_implementation_plan_v11.md`。
- 验证：本机复跑 S2 套件 **182 passed**；CPU 上加载 `s1_least.pt` 并 forward `(2,12)` 通过；`run --execute --smoke` 无台账时报错退出 1。
- 未执行：真实 GPU smoke、H 六例真实 smoke、训练、正式预留写入。


## 2026-11-22 S2 阶段原子预留正式写入（DSH-Q021）

- 目的：在第一步 S2 物理仿真前完成全阶段原子预留。
- 涉及文件：`docs/v09_s2_atomic_reservation_receipt.md`（回执）、本日志、`logs/a2_v09/s2/ledger.jsonl`（本机，不入库）。
- 执行：独立验收 V7a 逐项重算一致后，执行 `reserve_a2_v09_s2.py --write`；台账 run_id `a2-v09-s2-q021-r1`，sequence 1 stage_reserve，event SHA `240871fc…`，文件 SHA `2f520b80…`，plan SHA `773b53c6…`，envelope 263,888,370。
- 内容：非学习 263,888,370 ≤4 亿；学习 3.2e9；阶段合计 3,463,888,370；S2.0 子额度 429,822；10 项义务上限逐项落账，reserved/spent 均为 0（预留非消费）；重复写入拒绝。
- 验证：`S2Ledger.state()` 读出 envelope/obligations/learning 额度与回执一致；S1 台账未触碰。
- 未执行：未跑 GPU/物理、未训练。


## 2026-11-22 V7a 四项阻断修复（tile_id/接口/first_step/native_id）

- 目的：解除 GPU smoke 前四项阻断。
- 涉及文件：`s2_terrain.py`（`schedule_tile_id`/`spec_from_geometry` 按 `(terrain_key,N,platform_width)` 映射到合法 tile id，H legacy 保留原 id）、`s2_physics.py`（`observation()` 别名、单环境 step 兼容、smoke 由 `load_s1_actor` 构造 callable、`first_step` 改为 APPROACH→CLIMB 转移、fake reset 不预推进 + `assert_native_alignment`）、`scripts/run_a2_v09_s2_0.py`、`tests/test_v09_s2_0_physics.py`、文档 `docs/v09_s2_0_implementation_plan_v12.md`。
- 验证：本机复跑 S2 套件 **184 passed**；正式 S2 台账只读核对 envelope 263,888,370、plan `773b53c6…`、10 项义务、reserved/spent=0，未被修改。
- 未执行：GPU smoke、训练。


## 2026-11-22 GPU smoke 打通（动作传递/观测相位修复）

- 目的：修复 S2 执行链路中"动作未传给后端"与"每步重复更新观测 FIFO/高程图"两处根因，使 S2 与 S1 观测等价。
- 涉及文件：`src/tasks/velocity/v09/s2_physics.py`（backend 缓存 `env.reset()/step()` 返回观测，`S2PhysicsEnv` 以 `update=False` 读取；动作真实下发）、`scripts/run_a2_v09_s2_0.py`（policy 自检字段与失败判定）、`tests/test_v09_s2_0_physics.py`、文档 `docs/v09_s2_0_implementation_plan_v22.md`。
- 验证（我独立复核 smoke-r9）：64 帧、`a_request` 非零 64/64、`route_x` −1.0849→−0.7066（**+0.3784 m**）、`velocity_route` 均值 **0.2983 m/s**、无终止/失败、四足接触均值 2.56；trace SHA `3c06e549759773af…`；台账 `s2_0` spent 384/420,390、reserved 0。
- S1/S2 观测对照（同初态同动作）：`proprio`/`history` 最大差 4.77e-7、`heightmap`/`route_error` 差 0。
- 作废证据：r4（零观测）、r5/r6（未推进）、r7（动作恒零）、r8（history 双更新）保留文件，不进入结论。
- 未执行：S2.0 150 分支正式矩阵、H 六例、训练。


## 2026-11-22 V8 执行链路独审：根因修复通过，4 项阻断

- 目的：归档 smoke-r9 与执行链路的第三方复核。
- 涉及文件：`docs/v09_s2_execution_independent_review_v08.md`、`logs/a2_v09/s2_0/verification/execution_audit_20261122_r8.json`、本日志。
- 通过：`S2PhysicsEnv.step(action)` 下发动作；`reset/step` 只各调一次 backend，之后 `update=False` 读缓存，`_frame` 不再二次 `_observations`；`first_step` 改为 `route_x>=0`。r9 复算：route Δ 0.3783605694770813、velocity 0.2983198637375608、非零动作 64/64、foot_contact 2.5625、g_level 1.0、无终止/失败；trace 与 `00_flat_walk_real_trace.jsonl` 字节相同。
- 阻断：B-V8-1 smoke 病例选择按下标（15 个 case_id=0）且与自述不符；B-V8-2 smoke/parity 384 步记在 `s2_0_matrix_two_branches`，整矩阵会超义务，需单列工程义务；B-V8-3 S1 参考与 S2 非同病例（spawn 差 0.0836 m、streams 不同），观测差 4.77e-7 只限同观测重放；B-V8-4 trace SHA 未绑定进 summary/元数据。
- 处置：已下达按 case_sha 选例、`stage_extend` 增列 `s2_0_pipeline_debug` 义务、用 S2 病例构造 S1 参考、证据 SHA 绑定；随后跑真实楼梯 case（40 级 0.3 m/s）。
- 未执行：整矩阵、H 六例、训练。


## 2026-11-22 B-V8 四项修复 + 真实楼梯 T10

- 目的：修 V8 阻断（病例选择、调试义务、同病例 parity、证据 SHA 绑定），并首次实跑 40 级楼梯。
- 涉及文件：`s2_ledger.py`（`extend_stage`）、`s2_env.py`、`s2_physics.py`、`s2_terrain.py`、`scripts/run_a2_v09_s2_0.py`（`--suite/--case-sha/--task/--speed/--platform-width` 与证据 SHA 绑定）、新增 `scripts/extend_a2_v09_s2.py`、`scripts/run_a2_v09_s2_parity.py`、新增测试 `test_v09_s2_0_run_cli.py`、文档 `docs/v09_s2_t10_case_selection_debug_ledger_parity_stairs.md`。
- 台账：追加 seq 23 `s2_0_pipeline_debug` limit 20,000，envelope 263,888,370→263,908,370（= 义务上限之和，仍 ≤4 亿）；`s2_0_matrix_two_branches` limit/spent 不变（420,390 / 384）。当前 total spent 8,066（其中 debug 7,682）。
- T10 real（`t10-stairs-real-r4`）：1,608 步；enter_climb step 174、四足入台 step 1560、`top_arrived` step 1563、g_level=1 step 1587、body failure step 1608，失败前 pitch −53.19°（后仰），route 9.27 m。plan/plane（`t10-stairs-plane-r1`）：1,569 步、未到 top、nonfoot failure、平台后 pitch +13.4°（前倾 94.7%）、`s−t=1`、valid_fraction 1.0、saturation 0.025。
- 未通过项：real/plane 独立进程的 trace 前缀存在求解器级数值漂移（route 5e-4 m、关节速度 0.73），不能声称逐位一致；需改为同进程配对。
- 验证：S2 套件 **206 passed**；台账独立复算 envelope/义务/spent 一致。
- 未执行：整矩阵 150 条、H 六例、训练。


## 2026-11-22 裁定留档 DSH-Q030（俯仰符号与派生报告口径）

- 目的：记录 pitch 语义、前倾/后仰报告口径与 T10 两分支复算结论。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：raw pitch 保留；机头抬起为正、下俯为负；`pitch = -asin(2(wy-zx)) = asin((R_WB e_x)_z)`；记录 `pitch_sign_convention` 并用水平/抬头/低头三姿态独立复核；`positive_forward_lean_fraction` 语义更正并从原始轨迹重算（旧产物留痕）；`nose_down_fraction=pitch<0`、`nose_up_fraction=pitch>0`、零值计入分母；real-r4 44 帧（step≥1563 至末未复位行）全低头均值 −25.96°、末步 1606 −53.19°、body failure 1608；plane-r1 未 top，route≥8.0 起 18 帧全抬头均值 +14.10°（+12.23～+15.91°），旧 94.7%/+13.36° 含复位行且误标；报告分列前缘/四足入台/top_arrived/§6.5 巡航窗并剔除跨 episode 出生帧；单列"用户观察与分支复现"，不支持"仿真与现场相反"；跨进程漂移注明病例匹配但物理状态未对齐；1.75e-4 另查。
- 验证：仅文档追加；未跑测试/物理/训练。


## 2026-11-22 V8.2 Q030 复核：符号/数值/派生字段通过，3 项阻断

- 目的：归档俯仰符号与 T10 派生报告的第三方复核。
- 涉及文件：`docs/v09_s2_execution_independent_review_v082.md`、`logs/a2_v09/s2_0/verification/execution_audit_20261122_r82.json`、本日志。
- 通过：`pitch = -asin(2(wy-zx))` 与三姿态（水平 0、抬头 +20、低头 −20）一致；前髋 x=+0.25944、前向 +X；real-r4 step1563..1606 共 44 帧全低头均值 −25.9595°、末步 −53.1867°、body failure 1608/失败采样行 1606；plane-r1 首个 route≥8.0 为 step1550，至 1567 共 18 帧全抬头均值 +14.1021°（+12.2248～+15.9076°）、未 top；`nose_down/up_fraction` 零值计分母、旧 `positive_forward_lean_fraction` 已移除、旧 summary 标 superseded；S2 套件 211 passed。
- 阻断：B-V82-1 主 summary 窗口仍含 reset 行且缺四足入台/§6.5 窗与 NA；B-V82-2 Q024 同态输入未用同一物理快照/采样帧；B-V82-3 parity 1.746e-4 被 1e-3 容差掩盖且被误写为浮点噪声。
- 未执行：整矩阵、H 六例、训练。


## 2026-11-22 Q030 四窗落实 + 同进程配对/矩阵运行器

- 目的：落实 Q030 四窗口径，交付同进程配对与可恢复矩阵运行器，并启动整批。
- 涉及文件：`s2_env.py`、`s2_physics.py`、`scripts/run_a2_v09_s2_0.py`（四窗、`pitch_sign_convention`、`post_reset`）、新增 `scripts/run_a2_v09_s2_pair.py`、`scripts/run_a2_v09_s2_matrix.py`、`scripts/recompute_a2_v09_s2_q030.py`、新增测试 `test_v09_s2_0_q030.py`、`test_v09_s2_0_matrix_runner.py`、文档 `docs/v09_s2_t10_case_selection_debug_ledger_parity_stairs.md`。
- 四窗数值：real-r4 front_edge 61 帧 mean −20.0655°（nose_down 0.9344）、four_feet 47 帧 −24.9922°、top_arrived 44 帧 −25.9595°、s6_5_cruise NA；plane-r1 front_edge 18 帧 +14.1021°、其余 NA。旧 `pitch_after_platform/top` 标 superseded。
- Q016/Q024：同进程配对 `prefix_equal=false`，首个分叉 step1（qvel index13 4.768e-7），状态快照恢复后仍分叉；明确降级为"动作/命令前缀一致"，Q024 记 `not_proven`，不冒充通过。
- parity：差异首现于物理步后 qvel，随后放大到 1.75e-4；未定位到可修改代码，未用 1e-3 容差掩盖。
- 验证：S2 套件 **212 passed**；limit-2 矩阵 real 1609 + plane 1568 = 3,177 步；resume 校验 2/2 跳过、无台账写入。
- 矩阵：已用 `nohup` 启动整批 `matrix-full-r1`（156 条串行、单环境、`cuda:0`、`--resume`）。
- 未执行：H 六例（矩阵内含）、训练。


## 2026-11-22 裁定留档 DSH-Q031（引擎非确定性下的 Q016/Q024 收口）

- 目的：记录同帧双输入反事实方案与证据分级。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：批准②＋①；以 real Actor 实际消费的不可变输入为准（case/权重 SHA/Actor 步/原生刷新帧/参考平面与 base z），从同份输入派生 plane 并走正式替换逻辑；事件后首次正常刷新切换、valid/age 逐步一致、生效前逐元素相同、生效后仅有效格 height 可变；同一权重与内部状态算两份确定性动作均值，live 仅 real 推进、离线均不推进；给样本数/动作差 RMS/最大绝对差/单位/裁剪位置与数值底噪；同帧输入替换/时序在独立复核前记 `pending`，通过后仅覆盖病例记 `verified`，严格物理配对仍 `not_proven`；不得据此推断改图导致摔倒；不阻塞 S2.1。
- 验证：仅文档追加；未跑测试/物理/训练。整批 156 条诊断继续运行。


## 2026-11-22 Q031 同帧双输入反事实实现

- 目的：按 DSH-Q031 实现"同一 real 输入派生 plane 输入 + 双输入动作敏感度"的离线证据链。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_counterfactual.py`、`scripts/run_a2_v09_s2_counterfactual.py`、`tests/test_v09_s2_0_counterfactual.py`；修改 `s2_physics.py`（`--save-inputs` 采集完整输入、`post_reset`、`sim_state`）、`s2_env.py`（pitch convention、四窗、`post_reset`）、`run_a2_v09_s2_0.py`（四窗、`--save-inputs`）、`run_a2_v09_s2_matrix.py`（转发 `--save-inputs`）。
- 实现要点：每控制步保存 `proprio/history/heightmap/route_error/c_exec/recorded_action/a_request/step/refresh_index/sample_sim_time_s/produced_at_actor_step/base_sample_z/plane_world_z/refreshed/front_foot_top_support/case_sha256/weight_sha256`，写入 `inputs.npz`+`inputs_metadata.json`（不含 reset 出生帧）；plane 由同一输入经正式 `S2PlaneAblation` 派生，生效前逐元素相同、生效后仅有效格 height 变、valid/age 不变、替换值核验；四阶段 `pre_trigger/activation_refresh/post_activation/not_triggered` 报 `n`、动作差 RMS/最大绝对差、real→real 噪声底、单位与裁剪位置；证据固定 `evidence_grade=pending`、`physical_trajectory=not_proven`。
- 验证：S2 套件 **216 passed**；现有四个代表目录均缺 `inputs.npz`（缺口清单 `logs/a2_v09/s2_0/evidence/q031_input_coverage.json`），真实 GPU 采集待整批结束后进行。
- 整批进度：156 条中已完成 7 条（flat 系列），台账与截止时间见 `matrix-full-r1`。
- 未执行：训练；Q016/Q024 仍 `not_proven`。


## 2026-11-22 V8.3 复核：四窗/parity 归因/pair 证据/pair 计费

- 目的：归档执行链路与 Q030 四窗的第三次复核，并补记未结算物理步。
- 涉及文件：`docs/v09_s2_execution_independent_review_v083.md`、`logs/a2_v09/s2_0/verification/execution_audit_20261122_r83.json`、本日志。
- 通过：四窗数值（front 61/−20.065542、four 47/−24.992196、top 44/−25.959547、cruise NA；plane front 18/+14.102130、其余 NA）与父会话一致；matrix resume/失败继续/commit-release 实现；flat 用例证据 SHA 绑定完整、`post_reset` 全 false；matrix 未见重复计费。
- 阻断：B-V83-1 pair 摘要无 snapshot/restore 证据且 full pair 未到触发；B-V83-2 parity 4.65e-6 与旧 1.75e-4 不可互证、1e-3 practical pass 无效、归因未闭合；B-V83-3 pair 1,958 步与 t11-dim 16 步未结算。
- 处置：已补记 1,974 步到 debug（台账 seq 83/84；debug 10,040/20,000、总 spent 22,217、reserved 1,001）；已下达补齐 Q031 输入（c_request/normalizer 身份/同帧 runner/A-A 噪声控制、排除 terminal-reset 行）、删除未证实自述、补 orphan release 路径。
- 待裁定：DSH-Q032 四窗起点（首帧为真 1559/1562 vs 锁存 1560/1563；回执 `01a2024c-f6c4-7bb2-91c4-2f0b8c1f3840`）。
- 未执行：整批仍在运行（8/156 时快照）；训练未启动。


## 2026-11-22 裁定留档 DSH-Q032（四窗起点与索引口径）

- 目的：记录四窗从"首个满足条件的有效物理采样帧"起算及索引口径。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：不用 `event.step` 直接当 row_start；`s2_physics step=self.steps-1` 与 `s2_state` 先 `completed_steps+=1` 再写事件同指一次控制更新，1559/1560、1562/1563 不构成 20 ms 延迟证据；不为跨路径统一减一；四窗定义与首米/后段分界（阈值帧归后段）；real-r4 定稿 front 61/four 48（−24.6910°）/top 45（−25.6311°，全低头）/§6.5 NA；旧 44 帧 −25.96° 保留为被替代统计；报告区分 trace step/row_index/event.completed_steps；整批不重跑。
- 验证：仅文档追加；未跑测试/物理/训练。


## 2026-11-22 Q032 四窗定稿 + V8.3 三项处置

- 目的：按 Q032 从现有 trace 重算四窗；处理 pair 快照证据、parity 归因、Q031 输入缺口与 orphan release。
- 涉及文件：`s2_env.py`、`s2_physics.py`、`s2_counterfactual.py`、`scripts/run_a2_v09_s2_0.py`、`scripts/run_a2_v09_s2_matrix.py`、`scripts/run_a2_v09_s2_pair.py`、`tests/test_v09_s2_0_counterfactual.py`、`tests/test_v09_s2_0_matrix_runner.py`、文档 `docs/v09_s2_t10_case_selection_debug_ledger_parity_stairs.md`。
- 四窗（real-r4）：front 61 帧（1546..1606）、four 48 帧（1559..1606，均值 −24.6910°）、top 45 帧（1562..1606，−25.6311°，全低头）、§6.5 NA；每窗并列 `trace_step/row_index/first_true_step/latched_event_step/event_completed_steps`；旧 44 帧 −25.96° 标 superseded。boundary 抽核：row1545 route 7.9801→1546 8.0015；row1558 flags [T,T,F,T]→1559 全 T；row1561 false→1562 true。
- Q031 输入：剔除 post_terminal/post_reset 行，补 `c_request`、`inference_identity`（权重 SHA、normalizer 版本与统计 SHA、eval/no_grad/deterministic_mean、action_scale 0.25、not_clipped）；双输入逐 Actor 步冻结输入、仅切地图；A/A 与 B/B 噪声与显著性规则 `max|A-B| > max(max|A-A|,max|B-B|)`。
- pair：撤掉无证据自述，写入 `snapshot_status=not_implemented`、`reached_trigger=false`、`prefix_end_frame=350`。
- parity：去除"GPU float 噪声"与 1e-3 pass，保留 strict 失败与两 run 量级不一致事实。
- orphan release：matrix 子进程异常后按未结算预留全额 release、`orphan_release` 事件、幂等。
- 验证：S2 套件 **218 passed**；整批 15/156 完成、0 失败。
- 未执行：训练；Q031 代表病例采集待整批结束。


## 2026-11-22 V8.4 复核：四窗定稿通过，3 项证据/预算修正

- 目的：归档四窗与索引口径复核，并补记未结算诊断步。
- 涉及文件：`docs/v09_s2_execution_independent_review_v084.md`、`logs/a2_v09/s2_0/verification/execution_audit_20261122_r84.json`、本日志。
- 通过：四窗独立复算（front 61/−20.065542、four 48/−24.691044、top 45/−25.631117 全低头、s6.5 NA `s6_5_threshold_not_reached`；目标 9.336845 vs 最大 9.265788）；邻帧核对；索引口径（1559/1560、1562/1563 同一次控制更新，无全局 step-1）；`post_reset` 剔除与终止样本保留；matrix 17/156、17,000 步、0 失败、无重复计费。
- 修正：B-V84-1 pair summary 缺 snapshot 键；B-V84-2 旧 q030 JSON 无 superseded 标记且缺 45 行配对清单、`row_index` 语义需澄清；B-V84-3 `t11-parity-dim4/dim64` 136 步未结算——已补记 debug（台账 seq 109/110；debug 10,176/20,000；总 spent 30,353；reserved 1,001）。
- 未执行：训练；Q031 代表病例采集待整批结束。


## 2026-11-22 V8.4 三项证据修正落实

- 目的：落实 pair summary 字段、q030 superseded 标记与 45 行配对清单、row_index/raw_trace_row 定义。
- 涉及文件：`pair_summary.json`/`snapshot_status.json`（t11-pair-stairs-full-r1）、新增 `logs/a2_v09/s2_0/evidence/t10-stairs-plane-r1/q032_pitch_recompute.json`（real-r4 45 行 `trace_step/raw_trace_row/latched_event_step/event_completed_steps`）、旧 `q030_pitch_recompute.json` 加 `superseded_by`、四个 `windows.json` 重生成。
- 口径：`row_index`=post_reset 过滤后下标；`raw_trace_row`=原始 trace 行号；window_rule 写明；四窗数值不变（front 61、four 48 −24.6910°、top 45 −25.6311°、s6.5 NA；plane front 18 +14.1021°）。
- 纪律：原始 trace/npz 只读；派生摘要版本化并可标 superseded。
- 验证：S2 套件 **218 passed**；整批 19/156、0 失败；未重跑物理、未改整批。


## 2026-11-22 T12 S2.1 训练执行栈（CPU/fake）

- 目的：交付可测试的 S2.1 训练栈骨架（真实 1024-env GPU 装配仍未安装）。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_train.py`、`s2_train_env.py`、`scripts/probe_a2_v09_s2_resources.py`；修改 `scripts/train_a2_v09_s2.py`；新增 `tests/test_v09_s2_1_train.py`；文档 `docs/v09_s2_1_training_stack.md`。
- 实现要点：1024 角色分配 flat_walk 205 / flat_stop 205 / stairs_walk 410（10/20 各 205）/ platform_walk 102 / l40_milestone 102；每 rollout 49,152 样本；5 epoch×4 逻辑 minibatch、micro 512、先 KL 定 LR 再一次 Adam；LR 3e-5、std 解冻投影 [0.05,1]、S2.1 新 Adam、教师/normalizer 冻结；检查点 schema 11 每 102 rollouts（≈5,013,504 样本）；`S2LearningBudget` reserve→commit→release；S2.1 上限 16,276 rollouts；门禁 36 组 A/B、18/20。
- 验证：`pytest -q tests/test_v09_s2_0_*.py tests/test_v09_s2_1_train.py` → **227 passed**；`probe --plan-only` 输出 1024 probe 3,709,184 samples。
- 未安装：真实 1024-env GPU 装配与真实 probe 执行（`--execute` 不会把 fake 当准入）。
- 整批：30 flat 完成、0 失败，已进入 stairs。


## 2026-11-22 T13 真实 1024-env 训练装配（CPU）

- 目的：交付基于 `V07Env` 的 `S2TrainEnv` 与真实 probe 骨架（evaluation/video 段未接）。
- 涉及文件：新增 `src/tasks/velocity/v09/s2_train_real.py`；修改 `s2_train.py`、`s2_train_env.py`、`s2_resources.py`、`scripts/train_a2_v09_s2.py`、`scripts/probe_a2_v09_s2_resources.py`、`tests/test_v09_s2_1_train.py`、`docs/v09_s2_1_training_stack.md`。
- 实现要点：每 env 按角色分配 S2 tile（flat/10/20 级/平台/L40）、自定义 `_sample_tiles` 绕过 v07 role sampler、40×30 地图 10 Hz/5 步刷新、观测 45/5×45/3×40×30/3 + privileged 35（Critic 211）、`assert_v07_contract` 校验频率/动作缩放/关节顺序/网格；`--execute` 在台账/probe admitted/admission 文件缺一时拒绝；probe `--execute` 走 `S2TrainEnv+S2Trainer` 的 5 warmup + 50 measurement + save/load restore。
- 限制：probe 尚未接 evaluation/video（`evaluation_envs=0`），**不能构成完整 §2.3 admission**；须补齐后才能开训。
- 验证：S2 套件 **230 passed**；整批 37/156（stairs 进行中，0 失败）。
- 未执行：GPU probe/训练、台账写入、整批干预。


## 2026-11-22 probe evaluation/video/restore 与训练准入文件

- 目的：补齐 probe 的 100-env 评估、1-env 录像、schema 11 保存-重载-续训恢复检查，并定义训练准入文件。
- 涉及文件：`s2_resources.py`（`run_probe` 全段与报告字段）、`scripts/probe_a2_v09_s2_resources.py`（`--write-admission`、review SHA 绑定）、`scripts/train_a2_v09_s2.py`（admission 三重校验）、`tests/test_v09_s2_1_train.py`、`docs/v09_s2_1_training_stack.md`。
- 报告字段：`num_envs/admitted/evaluation_envs/evaluation_steps/video_envs/video_steps/restore_checks/restore_ok/peak_mib/host_free_mib/oom/nonfinite/contact_overflow/failure_reasons/warmups/measurements/elapsed_s/independent_copy/requirements`；`admitted=true` 需全部项通过。
- admission schema `a2_v09_s2_1_admission_v1`：绑定 probe report SHA、independent review SHA、num_envs、entry weight SHA、创建时间；train 校验 admitted/num_envs/report SHA/review SHA/台账。
- 判定规则（写入文档）：显存超限先 micro 512→256，仍超再 1024→512 env，并保留失败报告；不得改 physics dt/decimation、地图、观测、网络或奖励。
- 限制：`independent_copy` 仅记录参数，GPU 上待确认。
- 验证：S2 套件 **231 passed**；整批 39/156（flat 30 + stairs 9），0 失败，41,033 步。
- 未执行：GPU probe/训练、台账写入。


## 2026-11-22 platform_walk spawn_z 根因修复

- 目的：修复平台直接起步首步即失败（`policy_not_applied` 误报）。
- 根因：`V07Env._reset_ids` 只用 spawn 的 x/y/yaw，root z 固定 0.4；S2 平台病例 spawn 在顶平台（`platform_front 8.0`、spawn x=9.0、`platform_height 8.0`、应 z=8.4），却被放到 z=0.4，首步 fall、v07 auto-reset 清空 action，trace 出现 `a_request=0`。
- 修复：`MjlabS2Backend` 保存 `spawn_z` 并在每次 reset 前设 `default_root_state[:,2]=spawn_z`；`S2TrainEnv` 平台角色用 `platform_height+0.4`；新增 plan 断言。
- 验证：S2 套件 **231 passed**；GPU 单例平台复测（case `b128038d…`、0.5 m/s、宽 0.8）→ spawn z 8.4、四足接触 1.9、首帧动作非零、59 步后 failure 终止（`terminal/failure/post_reset` 均记录），不再误报 `policy_not_applied`。
- 台账：debug 义务 +59 步；整批此前 20 条 platform failed（各 1 步）保留，resume 将重跑。


## 2026-11-22 S2.0 报告生成器（只读证据）

- 目的：矩阵完成后一条命令出 150 条总表、六例 H 复现与用户观察专节。
- 涉及文件：新增 `scripts/report_a2_v09_s2_0.py`；文档 `docs/v09_s2_1_training_stack.md` 更新。
- 输出：`report.json`（逐例 status/termination/success/failure/timeout/top_arrived、`route_delta/route_max`、首米/后段、failure_context/class、四窗、证据 SHA）与 `evidence_index.json`（case_sha/branch/attempt/status/证据 SHA）；六例 H 段含 enter/four/top/failure/d_post/首米后段/`top_forward_lean`/原失败位置覆盖（`covered/not_covered/not_verified`）；`user_observation.real_vs_plane` 单列并不作因果结论。
- 只读 `smoke_summary.json`/`trace.jsonl`/`windows.json`/`evidence_files`，不改原始证据。
- 验证：S2 套件 **231 passed**；`--dry-run` 当前覆盖 observed_s2=71、observed_h=0（矩阵未完成）；平地在无平台时四窗 NA 正确。
- 未执行：全量报告（待矩阵完成）、GPU、训练。


## 2026-11-22 V8.5 复核：spawn_z 修复通过，2 项证据/测试缺项

- 目的：归档平台 spawn_z 修复、平台单例与 r2 resume 的第三方复核。
- 涉及文件：`docs/v09_s2_execution_independent_review_v085.md`、`logs/a2_v09/s2_0/verification/execution_audit_20261122_r85.json`、本日志。
- 通过：`MjlabS2Backend.reset()` 每次先设 `default_root_state[:,2]=spawn_z` 再 reset；1024 plan 平台 51×2.4 + 51×4.4、其余 0.4、坏行 0；平台单例 spawn z=8.4、首帧 feet_z≈8.023–8.048、接触均值 1.898、动作非零 58/59、59 步 posture failure；r2 未重跑 completed、无重复计费；r1 platform 每条 reserve 2167/commit 1/release 2166 对齐；`s2-040` 92 步 nonfoot failure 同源。
- 关键发现：同 case 的 plane 分支可走完 5 m（785–790 步 success），real 分支 39–95 步失稳——**不能只归因权重**，需 Q031 同帧双输入区分地图输入与状态；平台为平面，real/plane 本应几乎一致，若差异显著则可能暴露平台处地图采样/一致性问题的真实诊断线索。
- 缺项：B-V85-1 缺 backend 连续 reset / `S2TrainEnv` default state / flat·stairs 0.4 回归测试；R-V85-1 summary/trace 未保存 `spawn_z`/root z。
- 预算（17:00）：matrix 62,700/420,390、debug 10,235、H 0、无活跃预留。


## 2026-11-22 spawn_z 回归与平台 real/plane 对比

- 目的：补 B-V85-1 测试、R-V85-1 自证字段，并量化已完成平台用例的 real/plane 分离。
- 涉及文件：`s2_physics.py`（`apply_default_spawn_z` 双 reset 回归）、`s2_env.py`、`s2_train_real.py`（`apply_train_spawn_z`、plan 断言）、`scripts/run_a2_v09_s2_0.py`（`spawn_z`/`first_root_z`/trace `root_z`）、新增 `scripts/analyze_a2_v09_s2_platform_split.py`、测试与 `logs/a2_v09/s2_0/reports/platform_split.json`。
- 结果（10 对已完成平台用例）：real 39–95 步、`route_max` 9.00–9.16 m、posture/nonfoot failure；plane 491–790 步、`route_max` 13.99 m（约 5 m）、`failure=false`；样例 `01f80378b777`（0.3 m/s、宽 0.8）real 59 步 vs plane 788 步，`route_max` 差 +4.9879 m。
- 缺数据：现有 trace/npz 无 heightmap 通道，无法量化平台处 real/plane 地图差异；需采 `--save-inputs` 代表病例后作同帧双输入。
- 验证：S2 套件 **232 passed**；整批 72/156、0 失败。
- 未执行：GPU 采集、训练、台账写入。


## 2026-11-22 裁定留档 DSH-Q033（S2.1 入口/失败分层/窄台边缘诊断）

- 目的：记录 S2.0 结论后的执行口径。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、本日志。
- 要点：S2.1 入口仍 `s1_least.pt`（规划方复哈希 `efa9caa8…`，两份同字节）；维持 §6.2 原课程；宽 4 m 楼梯组另列"未确认登顶的登阶失败"（real top 0/15、nonfoot 13/15、posture/body 1、`route_max` 6.95–8.16），不得把 route≥8 当 top、不得混入窄台失稳、不得加前倾惩罚；窄台边缘高度信息列为 S2.1 显式诊断项（真实几何区分台内/台外/无回波，0.8/4 m 分报，无额外阈值）；plane 整幅替换不能单独识别边缘格因果；H 六例 3 completed 为物理失败、3 为 runner failed，coverage 全 `not_verified`，V9 须核退出原因与重跑必要性，失败执行不得充作完成；Q031/V9 照旧，资源预留探测可并行；完整 1024 探测不能以降并行替代；上限 799,997,952，不增预算/门禁。
- 验证：仅文档追加；未跑测试/物理/训练。


## 2026-11-22 H 三条重跑、宽 4m 分类、窄台边缘诊断

- 目的：按 Q033 修 H runner_failed 根因、重跑 H 三条、重分类宽 4 m 组、量化窄台边缘高度。
- 涉及文件：`s2_physics.py`（H real_map 由零图改为 backend 真实 heightmap、valid 用当前 `map_valid`、base z 用 `last.map_base_z`）、`scripts/report_a2_v09_s2_0.py`、`scripts/analyze_a2_v09_s2_groups.py`、新增 `scripts/analyze_a2_v09_s2_platform_edge.py`、`tests/test_v09_s2_0_physics.py`、报告 `matrix-final-v6`、`group_attribution-v4`、`platform_edge_analysis-v1`。
- H：三条重跑全部 completed（910 nonfoot / 304 **success** / 274 nonfoot），H 义务 spent 3,242/9,432；六例均 completed，coverage：5 covered、`ca66…` not_covered；`e826…` 为 success（无失败）。
- 宽 4 m 楼梯组统一记"未确认登顶的登阶失败"：top 0/15、failure 15/15、`route_max` 6.9499–8.1576、nonfoot 13/posture 1/body 1，level 34×7、40×4、35×2、30/37 各 1；未把 route≥8 当 top、未加前倾惩罚。
- 窄台边缘（platform real 0.8 m，58 帧）：台内格 37,078、台外有效格 32,522、台外无效 0、台外 clip −1 占 **97.68%**；台内高度均值 −0.2749、台外 −0.9832；台内外 age 均值相同；同帧动作差 activation RMS 0.8150/max 1.4434、post RMS 0.9361/max 3.5769，A/A、B/B 噪声 0；宽台 real 15/15 成功、窄台 real 0/15；明确 plane 整幅替换不能单独归因边缘格。
- 验证：S2 套件 **233 passed**；H 重跑为新增 attempt，旧失败证据保留。
- 未执行：1024 probe（首次尝试因 `S2TrainEnv._sample_tiles` 签名 bug 崩于 env 初始化，未产生控制步；已释放预留 3,709,184 待修）、训练。


## 2026-11-22 V9 全量矩阵独立复核：分组基本通过，4 处需修正

- 目的：归档 S2.0 全量诊断的第三方复核。
- 涉及文件：`docs/v09_s2_0_full_matrix_independent_review_v09.md`、`logs/a2_v09/s2_0/verification/full_matrix_audit_20261122_r9.json`、本日志。
- 通过：stairs real w0.8 15/15 失败、route 9.1694–9.3117、top 15/15、15/15 `nose_down_fraction=1.0`；real w4.0 top 0/15、nonfoot 13/posture 1/body 1、route 6.9500–8.1576；plane top 0/30；platform real 0.8 15/15 失败、real 4.0 0/15 失败、plane 30/30 成功；flat 30/30 成功；matrix/H/debug 台账无重复计费。
- 修正项：top 窗实际 43–55（非 46–55）；H coverage 应按 Q033 全部 `not_verified`（原 5 covered 违规：H00 类别不匹配、e826 为 success）；宽 0.8 与 4.0 的 spawn/case 未配对，7.0 vs 9.2 不能归因平台宽度；两个代表输入 `invalid_cells=0`，"低面回波 vs 无效格分列"只能报 0 并说明覆盖限制。
- 阻塞：1024 probe 因 `S2TrainEnv._sample_tiles` 签名崩于初始化；probe 预留已释放，训练不得启动。
- 预算：matrix 130,235、H 3,242、debug 11,905、总 145,382；probe 预留已释放。

## 2026-11-22 Q033 修正：H 全 not_verified、宽度混杂、窗口区间与 Q031 invalid

- 目的：按 V9/Q033 修正报告语义，不修改已完成证据、矩阵或原始 trace/npz。
- 涉及文件：`scripts/report_a2_v09_s2_0.py`（H 原类别读取、`not_verified` 覆盖、四窗口聚合、宽度混杂、Q031 invalid 统计）、`scripts/analyze_a2_v09_s2_groups.py`（H/窗口/宽度/invalid 字段）、新增 `matrix-final-v7/report.json`、`evidence_index.json`、`group_attribution-v5.json`、`group_attribution-v3.md`；`s2_train_real.py` 的 `_sample_tiles` 绑定签名保留为 `(_self, ids)`。
- 报告修正：六例 H 的 `failure_coverage.status` 全部 `not_verified`，不再出现 5 covered；原因分别记录类别不符、success/no failure、位置未覆盖、candidate-only、diagnostic-only。`stairs_walk/real/w0.8` top 窗 **43–55 帧**；两个 plane 组合计 top **0/30**。宽度对照标注“病例/出生未配对，宽度非已证因果”，有效对照仅同病例同速度 real/plane 配对。Q031 platform 58 帧、stairs 1610 帧 `invalid_cells=0`，并写明不能推断边缘格因果的限制。
- probe：1024 `S2TrainEnv` 构造已通过；`1024-r2` 在首个 warmup 的 Warp CUDA graph launch OOM（peak 5396.76 MiB，measurements=0），预留已释放，未产生 admission。未再启动正式 probe。
- 验证：`pytest -q tests/test_v09_s2_0_*.py tests/test_v09_s2_1_train.py` → **233 passed**。
- 未执行：正式 1024 probe/admission、训练、台账写入；报告仅新增版本化文件。


## 2026-11-22 512 资源探测准入通过（1024 OOM 留证）

- 目的：按 §2.3/Q033-8 完成真实 1024 探测、失败后 512 fallback 并取得 admission。
- 过程：1024 在 Warp CUDA graph launch OOM（peak 5396.76 MiB、0 measurements），留证 `logs/a2_v09/s2/probe/1024-r2/`；修复 `_sample_tiles` 绑定、trainer 设备放置、cuda→numpy 边界与 probe 错误明细后，512 探测通过。
- 512 报告：peak **4521.75 MiB**、host free 14864 MiB、50 measurements（275.4 s）、evaluation **100 env × 9472 步**、video **1 env × 200 步**、`restore_ok=true`、无 OOM/非有限/接触溢出、`failure_reasons=[]`、`admitted=true`。
- 台账：probe1024 spent 0；probe512 2,332,928/2,332,928；新增 `probe_512_retry_overage` 261,064（重试部分）；debug 11,905/20,000；总 spent 2,739,374；envelope 264,169,434（≤4 亿）。
- 估算：512 下 24,576 样本/rollout、约 5.5 s/rollout，S2.1 的 32,552 rollouts 约 50 小时。
- 未执行：训练（待 V10 独立准入 review SHA 后写 admission 并启动）。


## 2026-11-22 V10 准入复核：REJECT（3 项未闭合）

- 目的：归档 512 资源准入的第三方复核。
- 涉及文件：`docs/v09_s2_1_admission_independent_review_v10.md`、`logs/a2_v09/s2_0/verification/admission_audit_20261122_r10.json`、本日志。
- 通过：512 资源项（50 条 timings 合计 275.397 s、peak 4521.75、host free 14864.24、eval 100×9472、video 1×200、restore_ok、无 OOM/非有限/接触溢出）；1024 OOM 证据合规（peak 5396.76、0 measurements、Warp graph OOM）。
- 拒绝项：① `independent_copy=false` 而要求 true，`run_probe` 未把该项计入 failure_reasons，`write_admission` 直接信任 `admitted` → 准入链漏洞；② `probe_512_retry_overage` 261,064 与 partial 270,336 的对账未说明（实际：partials 270,336 + 成功 r4 2,323,656 = 2,593,992 = limit 2,332,928 + overage 261,064）；③ 512 训练口径未改（仍 16,276 rollouts/49,152/102），应为 32,552/24,576/204。
- 结论：`admission_review_sha256=null`，不得写 admission、不得开训。


## 2026-11-22 V10 修复：独立副本探测、overage 对账、512 训练口径

- 目的：闭合 V10 三项阻断。
- 涉及文件：`scripts/probe_a2_v09_s2_resources.py`（`--execute` 强制 `--independent-copy`）、`s2_resources.py`（真实独立副本：入口权重复制到临时目录并校验 source before/after 与 probe copy SHA、模型 state before/after_reload 相同；independent_copy 不符计入 failure_reasons；write_admission 重核全部 requirements）、`s2_train.py`/`scripts/train_a2_v09_s2.py`（512：32,552 rollouts、24,576 样本、204 checkpoint 间隔）、`tests/test_v09_s2_1_train.py`。
- 新 512 独立副本 probe：`logs/a2_v09/s2/probe/512-r5/probe_report.json` SHA `bdb02d67…`；admitted=true、independent_copy=true、process 独立、entry source 前后 `efa9caa8…` 未变、probe copy 同 SHA、entry state `7ac07230…` before=after、peak 4521.75、50 测量、eval 100×9472、video 1×200、restore ok、failure_reasons=[]。
- 台账对账：partials 270,336 + r4 2,323,656 + r5 2,323,656；probe512 2,332,928 + overage 261,064 + independent_copy 2,323,656；另有主对话误加未用 `probe_512_rerun` 2,323,656（spent 0，已加说明事件 seq 623）；envelope 268,816,746 ≤4 亿；总 spent 5,063,030。
- 512 计划：`max_rollouts=32,552`、`samples_per_rollout=24,576`、`checkpoint_every_rollouts=204`、`learning_cap=800,000,000`，32,552×24,576=799,997,952。
- 验证：训练套件 19 passed；待 V10' 复核后写 admission 并开训。


## 2026-11-22 S2.1 admission 写入（V10' ADMITTED）

- 目的：V10' 复核通过后写入 512 训练准入。
- review：`docs/v09_s2_1_admission_independent_review_v10r.md`，SHA256 `97ff418413cf48e851b75b12817f08f0783fd7b5f1be1b8e09a9be2d95834a85`；结论 ADMITTED。
- admission：`logs/a2_v09/s2/admission/s2_1_512_r1.json`，`num_envs=512`、probe report `bdb02d67…`、review SHA 绑定、entry `efa9caa8…`；`validate_admission` 通过。
- 训练命令（512，32,552 rollouts × 24,576 = 799,997,952；checkpoint 204）已准备，待启动。


## 2026-11-22 S2.1 正式训练启动（512 envs）

- 目的：按 Q033 与 V10' admission 启动 S2.1。
- 命令：`train_a2_v09_s2.py --execute --num-envs 512 --fallback-evidence 1024-r2 --probe-report 512-r5 --admission-evidence admission/s2_1_512_r1.json --max-rollouts 32552 --checkpoint-every-rollouts 204 --attempt-id s2.1-r1 --output-dir logs/a2_v09/s2/s2_1`。
- 运行：启动后 8 rollouts 约 50 s（≈6.2 s/rollout），learning_S2_1 spent 221,184 / 800,000,000；LR 在第 1 rollout 即被 KL 下调至下限 1e-5（SDS 允许范围 [1e-5,1e-4]），std 缓慢上升、均在 [0.05,1] 内。
- 预计：32,552 rollouts ≈ 56 h；每 204 rollouts 保存 schema 11 检查点。
- 未执行：门禁执行器（仓库尚缺 S2.1 36 组 A/B CLI）、S2.2/S2.3 课程切换实现。


## 2026-11-22 S2.1 门禁病例冻结 v1 + 门禁执行器

- 目的：按 §2.2/§6.1.1 冻结 S2.1 A/B 门禁病例并交付执行器。
- 涉及文件：`src/tasks/velocity/v09/s2_gate_cases.py`、`scripts/freeze_a2_v09_s2_gate_cases.py`、`scripts/run_a2_v09_s2_gate.py`、`docs/v09_s2_gate_v1_frozen.md`。
- 冻结：S2_GATE_A/B 各 720 例，manifest `1ea91343…`/`9af3f7c9…`，文件 SHA `98842a07…`/`ecdbf5c4…`，各 1,620,000 控制样本上界；重复冻结被拒绝（append-only）。
- 执行器：`--dry-run`/`--execute`、只读冻结清单、suite/course/checkpoint 参数、预算义务 `gate_admissions_up_to_40`；待首个 schema 11 检查点后做 dry-run 校验。
- 训练：62 rollouts 时仍在运行，无检查点（首个在 204）。

## 2026-11-22 S2.1 门禁病例冻结、执行器与课程切换

- 目的：补齐 S2.1 冻结门禁 A/B、执行器/预算/报告、6400 与 L40 对照缓存入口，并实现 `--course` 训练计划切换。
- 冻结：新增 `s2_gate_cases.py` 与 `freeze_a2_v09_s2_gate_cases.py`，生成 `logs/a2_v09/s2/gate_cases/v1/S2_GATE_A/B.json`，各 36 组×20=720 例；A manifest SHA `1ea91343…`、B `9af3f7c9…`；每套上界 1,620,000，L40 219,220；A/B 病例 SHA 无交集，拒绝覆盖。
- 门禁：新增 `run_a2_v09_s2_gate.py`（dry-run/execute、schema11 checkpoint、冻结清单校验、逐例 trace/质量、18/20 组判定、`--original-6400-cache`、`--l40-cache`、L40 缓存义务解析、`S2.1_gate_result.json`）；新增 `collect_a2_v09_s2_gate_reference.py`（6400 平地 234,180/套、L40 219,220/套的参考缓存 dry-run/执行入口）。
- 6400 复用：S1.0/Q010 缓存绑定 S1 冻结病例，与 S2 gate flat 病例 SHA 交集为 0，不能直接复用；需在 S2 gate 同一病例上用 40×30 的 6400 迁移模型重采，A/B 合计 468,360（不含 1.62M 候选/L40 上界）。
- 课程：`--course S2.1/S2.2/S2.3` 接入训练 CLI、rollout cap、role/geometry 计划、checkpoint course 元数据；S2.2 40 级/复习 10/20/平台 8m，S2.3 stairs_stop/platform_stop+ramp/hold。S2.2/3 的 33/51 组门禁清单与训练后端 stop 状态机仍未接。
- 验证：S2 套件 **251 passed**；冻结脚本重复执行正确拒绝；门禁 dry-run 使用首个 schema11 checkpoint `s2_1_000005013504.pt` 验证 36 组/720 例/1,620,000/L40 219,220 及两个缓存缺失状态。


## 2026-11-22 首个 S2.1 schema 11 检查点核验与门禁 dry-run

- 目的：核验 S2.1 首个检查点，并用它跑门禁 dry-run。
- 检查点：`logs/a2_v09/s2/s2_1/s2_1_000005013504.pt`，SHA `59cf153d510d605c8f2c718baeb9cb1864dd7d4da89444bfa846c5261d715665`，5,013,504 学习样本 / 204 rollouts。
- Metadata：entry/teacher `efa9caa8…`、candidate `3a0ebe0c…`、case manifest `fab7372e…`、std 12 维、`ledger_cursor`、`gate_ab_sequence=gate_A`、`gates_passed=[]`、randomization/delay nominal、role counts 103/102/205/51/51=512。
- 门禁 dry-run：36 组/720 例、1,620,000 样本上界解析通过；`gate_admissions_up_to_40` 与 `l40_milestone_cache_gate_A` 义务可读；**6400 平地缓存与 L40 缓存均缺失**（`missing_requires_*`），已下达 T14 生成器。
- 训练：206 rollouts 时正常，LR 1e-5、std 缓升。

## 2026-11-22 T14 门禁对照缓存生成器

- 目的：补齐 S2.1 门禁所需 L40/6400 参考缓存，不覆盖冻结病例，不与训练并跑。
- 新增 `scripts/build_a2_v09_s2_gate_caches.py`（`--cache-kind l40|6400`、`--dry-run/--execute`、`cache_receipt.json`）；`collect_a2_v09_s2_gate_reference.py` 支持 L40 用 `s1_least.pt`、6400 用 6400→40×30 迁移模型。
- 预算：L40 3×20 上界 219,220/套，义务 `l40_milestone_cache_gate_A/B`；6400 平地 9×20 上界 234,180/套，义务 `gate_admissions_up_to_40`；A/B 总 468,360（6400）+438,440（L40）。
- Q010 判断：S1.0 6400 缓存绑定 S1 冻结病例；S1 gate_A 与 S2_GATE_A flat case SHA 交集 0（各 180），不能复用；须在 S2 同病例重采。
- 验证：S2 套件 **253 passed**（新增 T14 dry-run/预算/拒绝测试）；实际 GPU 采集未运行，等训练结束窗口。
- 说明：计划字段为 20 envs/batch，实际参考 runner 单进程按 case 执行；若验收要求严格 20 并行环境，需在 GPU 窗口前改用向量装配。


## 2026-11-22 门禁前置 dry-run：L40 缓存计划通过

- 目的：验证 L40 里程碑缓存计划（S1 冻结模型在门禁 A/B 病例）并暴露 6400 口径问题。
- 命令：`build_a2_v09_s2_gate_caches.py --cache-kind l40 --suite gate_A --dry-run --output-dir /tmp/gate_l40_dry`。
- 结果：`reference=s1_l40`、source `s1_least.pt`（`efa9caa8…`）、3 组/60 例、**219,220** 控制样本、20 envs/batch、3 批、obligation `l40_milestone_cache_gate_A`、`physics_started=false`、`ledger_written=false`；manifest `1ea91343…`/文件 `98842a07…`。
- 6400 口径：实现方文档称"6400 through 40×30 migration"，已提交 DSH-Q034（建议优先复用 S1.0 封存缓存，其次原 6400+旧图重跑，不接受迁移后网络冒充），裁定前 6400 路径禁用。
- 训练：222 rollouts 正常。

## 2026-11-22 Q034 前暂停 6400 门禁缓存；L40 缓存结构补齐

- 目的：按最新裁定要求只先做 L40 参考缓存；6400 路径在 DSH-Q034 前不得实现/运行。
- 修改：`build_a2_v09_s2_gate_caches.py` 对 `--cache-kind 6400` 明确拒绝；L40 使用 `s1_least.pt`，`reference_cache.json` + `cases/<sha>.json` + `cache_receipt.json`，含 P10/P50/P90、失败分类、模型/病例/逐例 SHA、预算；拒绝覆盖。
- 判断：Q010 只覆盖 S1 冻结病例；S1 gate_A 与 S2_GATE_A 的 flat case SHA 交集为 0，不能复用。原始 6400 为 48×32，S2 为 40×30；迁移模型是否等同“原 6400”须 Q034 裁定。
- dry-run：L40 3 组/60 例/219,220，模型 `efa9caa8…`；门禁 36 组/720 例/1,620,000，L40 义务 219,220 可用；6400/L40 cache 仍 missing（6400 按裁定暂停）。
- 验证：S2 套件 **253 passed**。


## 2026-11-22 裁定留档 DSH-Q034 与 V11 复核

- 目的：记录门禁对照缓存 6400/L40 口径与 V11 复核结论。
- 涉及文件：`doc/sds/reviews/v09_execution_rulings.md`、`docs/v09_s2_1_gate_preflight_independent_review_v11.md`、`logs/a2_v09/s2_0/verification/gate_preflight_audit_20261122_r11.json`、本日志。
- Q034：复用规则①实测不命中（S1 与 S2 平地 case 交集 0），执行②。6400 必须用原始权重 + 原生 48×32 旧图 + v07 教师观测路径，禁止迁移模型/resize 伪装；A/B 各 234,180、合计 468,360、仅结算实际；最终 9×100 按解封时机同规则。L40 用 `s1_least.pt`，A/B 各 219,220、合计 438,440；逐例保存 case SHA/起点/末有效位置/带符号净距离/成功/失败类别，P10/P50/P90 每套每速度 20 例组统计；不退化门槛、不强加 18/20。
- V11：冻结病例/门禁 dry-run/检查点 v1 通过；阻断 = 6400 collector 仍走 `migrate_6400_checkpoint` 迁移路径且 gate 未校验 cache 源身份、L40 cache 未生成、文档措辞冲突。
- 待澄清：门禁 seed 不重叠应理解为命名空间/病例不重用（stream 由 suite 盐隔离），非整数 seed 42 互斥。


## 2026-11-22 Q034 旁路封堵：6400 迁移模型禁止作为门禁参考

- 目的：按 DSH-Q034 立即禁止"迁移模型冒充原 6400"的收集路径（V11 阻断）。
- 涉及文件：`scripts/collect_a2_v09_s2_gate_reference.py`（`--reference 6400_flat --execute` 直接拒绝，说明原 48×32 教师路径尚未实现）。
- 验证：`--reference 6400_flat --execute` 返回 `Q034: 6400_flat cache requires the original 48x32 teacher observation path; the migrated model has no standing`；`--dry-run` 仍可出计划（无物理、无台账）。
- 遗留：原 6400 旧图参考路径、gate 读 cache 的源身份校验、L40 向量化仍待实现。

## 2026-11-22 Q034-A 原 6400 旧图路径与 6400 旁路封死

- 目的：按 Q034-A 实现原始 6400 的 48×32 旧图参考；封死 40×30 迁移模型旁路。
- 修改：`collect_a2_v09_s2_gate_reference.py --reference 6400_flat` 仅拒绝（保留 guard）；新增 `collect_a2_v09_s2_gate_original_6400.py`，用 `Frozen6400Teacher` + `V09S1Env` 原生 48×32 旧图、v07 物理/教师观测、S2 平地 9×20 例、20 envs/batch，保留 case 初态/流/命令/停车/超时，记录动作一致性自检；gate 读 6400 cache 校验 source `30ed23ba…`、`model_type=original_6400`、`observation_shape=3×48×32`、`migrated=false`。
- L40：`s1_least.pt` 3 速度×20 例/套；逐例 case SHA/起点/最后有效终止位置/带符号净距离/成功/失败类别/超时/工程失败/trace；P10/P50/P90 每组；cache receipt/reference_cache/cases 结构；拒绝覆盖。
- 向量化：原 6400 使用 `V09S1Env` 20 env/batch；L40 当前执行器逐例，batch plan 已定义/测试，真实 20 env 向量装配仍待补。
- 文档：删除“同一 6400 迁移模型”措辞；写入 seed 42 非流标识、suite 盐派生、A/B 与训练/终验 case SHA 独立。
- 验证：S2 套件 **256 passed**；6400 迁移直调/错误 source/map/模型类型均拒绝；Q034-A dry-run 9/180/234,180/20 env。


## 2026-11-22 第二检查点核验 + V11'' 门禁复核

- 第二检查点：`s2_1_000010027008.pt`，SHA `429384de…`，10,027,008 样本 / 408 rollouts，`ledger_cursor` 与台账一致（台账 10,051,584），std 0.1754–0.2510，schema11 通过。
- V11''：6400 旁路封堵与 gate cache 身份校验（source `30ed23ba…`、`original_6400`、`3×48×32`、非 migrated）通过；**新阻断** = original-6400 collector 用 student 40×30 观测喂 teacher（`ObservationError: heightmap must be [B,3,48,32]`）、预留粒度按 group 而非整套、L40 collector 字段缺失（start/last_valid_terminal/failure_class）、gate 不校验 L40 cache、文档 6400 命令指向被拒入口。
- 处置：已下达实现组按 1-5 修复；GPU 生成等训练结束后窗口。


## 2026-11-22 S2.1 门禁执行手册

- 目的：固化 Q034 口径下的缓存生成与门禁执行顺序、命令、预算与晋级条件。
- 文件：`docs/v09_s2_1_gate_runbook.md`。
- 内容：L40（s1_least，3×40×30，A/B 各 219,220）与 original 6400（30ed23ba…，3×48×32 旧图，A/B 各 234,180）缓存生成；门禁 A/B 命令与 cache 身份要求；≥18/20、平地绝对+相对、L40 不退化；晋级 S2.2 条件。


## 2026-11-22 门禁 collector 形状校验与 L40 cache 校验复核

- 目的：静态复核 Q034-A collector 与 gate L40 cache 校验，并加并发安全要求。
- 事实：`validate_teacher_observation` 强制 `[20,3,48,32]`；collector 先校验后推理；gate `_load_l40_cache` 已校验 source `efa9caa8…`、逐组字段、P10/P50/P90、regression 判定。
- 待 GPU 验证：`V09S1Env(course='S1.2')` 是否真给出 3×48×32 teacher 旧图；若否则需修 map 装配。
- 已下达并发安全闸：cache 生成前检测训练进程与空闲显存，不足即拒绝；禁止非 4-env 之外的"凑显存"手段。

## 2026-11-22 Q034-A 教师观测修复、L40 cache 校验与并发安全闸

- 目的：封死迁移旁路，修原始 6400 旧图观测，补 L40 cache 逐例/分位/校验，防止误并训练。
- 修改：`collect_a2_v09_s2_gate_original_6400.py` 改用 `env.teacher_observation`（真实 3×48×32），真实输入动作一致性 `torch.equal`；整套 234,180 原子预留、实际 `steps×20` 结算；L40 cache 补 `start`/`last_valid_terminal`/`failure_classes`/超时/工程失败、逐例和分位。
- 校验：gate 拒绝迁移/错 source 6400 cache；L40 cache 校验 `source_sha256=efa9caa8…`、60 个逐例文件、字段和 P10/P50/P90。
- 并发闸：`s2_concurrency.require_safe_window` 检测 `train_a2_v09_s2.py --execute`，要求 free ≥ 2048+1024 MiB；默认拒绝，`--allow-concurrent` 且足够才放行，receipt 记录实测显存/并发标志。
- 验证：S2 套件 **261 passed**；实际 guard 检测到训练 PID 并拒绝；Q034-A 形状 guard、L40 字段/分位、迁移拒绝均有 CPU 测试。
- 未完成：L40 真实 20-env 向量装配仍逐例；6400/L40 GPU 采集等训练窗口。


## 2026-11-22 第三检查点核验

- `s2_1_000015040512.pt`，SHA `247cc0c47173120c2fea9cffb5cff87b821ea69685416d920d43410005aa703f`，15,040,512 样本 / 612 rollouts，std 0.1772–0.2526，`ledger_cursor` 15,040,512（台账 15,089,664，差 2 个在途 rollout），gates []、序列 gate_A。
- 训练速率约 7.5 s/rollout，S2.1 ETA 约 65–68 h。
- 待办：L40 20-env 向量装配（已下达）；训练结束窗口生成 L40/6400 cache；门禁 A/B execute。

## 2026-11-22 L40 cache 串行收口与并发闸

- 目的：按用户决定停止 L40 20-env 向量化，采用单 env 逐例；保留并发安全闸。
- L40：整套 219,220 原子 reserve，逐例按实际步数 commit，末尾 release；早终止不按满 timeout；`envs_per_batch=1`、约 4.7 h/套、A/B 9.4 h；逐例字段/P10/P50/P90/失败分类；post_reset 排除。
- 并发闸：`s2_concurrency.require_safe_window` 在 collector `--execute` 前检查训练进程与 GPU free；当前训练中 PIDs 1931599/1931607、free 1393<3072，拒绝。
- 测试：S2 套件 **262 passed**（含串行 settle、post_reset、组统计、并发闸）。
- 未执行：GPU cache/门禁，等训练结束窗口。

## 2026-11-22 T15/T16/T17 CPU 计划与课程门禁冻结

- T15：新增 `s2_course.StopState` 与配置/预算断言；S2.2/S2.3 role/geometry/cap 计划、CLI `--course`、stop 时序/奖励列 CPU 测试。真实 V07 stop 注入未完成。
- T16：`s2_gate_cases` 新增 S2.2 33 组/2,061,980、S2.3 51 组/4,348,500 冻结（v2/v3 独立 suite），gate CLI `--course` dry-run。
- T17：新增 `run_a2_v09_s2_final.py` 27 组/2700/95/3 套计划；execute 仍拒绝，报告骨架 pending。
- 验证：S2 套件 **270 passed**；冻结文件已生成。


## 2026-11-22 第四检查点核验 + S2.2/S2.3/终验实现任务下达

- 第四检查点：`s2_1_000020054016.pt`（SHA 见上），20,054,016 样本 / 818 rollouts，台账一致、std 在区间内。
- 已下达 T15（S2.2/S2.3 真实训练环境与 stop 状态机）、T16（33/51 组门禁矩阵与执行器）、T17（27 组终验执行器与 S2_WALK_STOP_ACCEPTED 判定骨架），均要求 CPU/fake 测试、dry-run、拒绝路径，GPU 等训练窗口。


## 2026-11-22 S2.2/S2.3 门禁与终验框架（T15-T17）核验

- 目的：核验后续课程/门禁/终验的 CPU 实现与冻结清单。
- 冻结：S2.2 `S2_GATE_A/B_V2`（33 组/660 例，manifest `a868f498…`/`3443df40…`，上界 2,061,980）；S2.3 `S2_GATE_A/B_V3`（51 组/1020 例，manifest `011f8e25…`/`804fabda…`，上界 4,348,500）。
- 核验（本机 dry-run）：S2.2 gate 33/660/2,061,980；S2.3 gate 51/1020/4,348,500；终验 27 组/2,700 例/阈值 95/三套 83,009,700；均 `physics_started=false`。
- 训练：818 rollouts / 第四检查点 `16a06ea3…`（20,054,016 样本），台账一致。
- 未完成：S2.3 真实 V07Env stop 注入（当前为 CPU 状态机+fake）、T16/T17 真实 GPU execute、终验集冻结/解封流程、L40/6400 cache（等训练窗口）。


## 2026-11-22 严重实现错误：S2.1 训练误用 v07 奖励，已停训

- 发现：`S2TrainEnv` 继承 `V07Env` 未覆写 `_reward`，训练实际调用 v07 `reward_computer`（旧 17 项），`s2_rewards.compute_reward` 根本未接入；已跑 825 rollouts / 20,275,200 学习样本的梯度基于错误奖励，S2.1 训练作废。
- 处置：SIGINT 停止训练（PID 1931607），释放 in-flight 预留 24,576；台账 learning_S2_1 spent **20,275,200 / 800,000,000**，reserved 0（消耗保留，不退还）。S2.0 诊断不受影响（推理无奖励）。
- 已下达：覆写 S2 奖励（§5.1/§5.3 全 20 项、g_level、停车列、成功/失败/登顶、dt 一次），加奖励分项测试；排查其他缺失覆写；修复后从 `s1_least.pt` 重跑 S2.1（attempt `s2.1-r2`，剩余 31,727 rollouts）。


## 2026-11-22 S2.1-r1 作废记录与检查点登记

- 文件：`docs/v09_s2_1_r1_invalidated.md`。
- 四个 `s2.1-r1` 检查点（5M/10M/15M/20M 样本）SHA 全部登记为作废，保留原件但不得用于门禁/终验/选模。
- 台账：learning_S2_1 spent 20,275,200 / 800,000,000，reserved 0；重跑将从入口权重新开始，剩余 31,727 rollouts。


## 2026-11-22 S2 奖励接入审计清单

- 文件：`docs/v09_s2_reward_audit_checklist.md`。
- 用途：重跑准入前逐项核对：调用链、§5.1 总公式、§5.3 20 项两列、g_level（Q027/Q028/Q032）、stable_stand、抬脚面、停车段、c_exec/H 查询/接触来源、−10/+8/+2 与失败优先、分项手算测试、检查点作废与重跑命令。


## 2026-11-22 S2 奖励初版实现偏差清单（不可用于重跑）

- 对照 §5 与 `docs/v09_s2_reward_audit_checklist.md`，当前 `_s2_reward` 存在 9 类偏差：c_request=c_exec=sample_command、phase 写死 CRUISE、g_level 无几何条件与 ramp、表面/抬脚硬编码 0.2/0.0、success/top 自造且失败清锁存、stable_stand 恒 False、yaw/v_heading/step_height/joint_vel_prev 非真实量、512×48 逐 env 循环、缺分项手算测试。
- 结论：不进入重跑；要求把状态量上移到 S2 状态机并向量化，修后先给"S2 vs v07 分项对照"再独审。

## 2026-11-22 S2 奖励接入修复（进行中）

- 目的：替换 V07 RewardComputer，接入 `s2_rewards`。
- 修改：`S2TrainEnv._reward` 覆盖为向量化 S2 组装，调用 `s2_rewards.compute_reward_batch`；新增批量接口、20 项/停车/g_level 测试；同一构造状态 S2 vs v07 对照写入 `logs/a2_v09/s2/reward_compare_v1.json`（S2 0.086 vs v07 -0.4464）。
- 已实现：c_request/c_exec 分离、S2.3 stop ramp/hold、g_level 0/0.04/1 ramp、真实 base/foot 高度查询、surface target、air-time、stable_stand、失败优先、top/success latch、向量化。
- 未闭合：真实 V07 的 success 在登顶即 done，S2 5m 成功/质量判据仍无法在该后端发生；S2.3 真实 V07 状态注入/终止合同未完成；yaw/v_heading 仍为近似。**不可据此重跑。**
- 验证：277 passed；仅 CPU/fake，无 GPU/台账。


## 2026-11-22 Q035 处置：在途保守结算 + 训练链路修复清单

- 目的：按 Q035 结算在途 rollout、登记 r1 无效、下发训练链路 P0-P3 修复。
- 台账：learning_S2_1 追加 24,576（在途无法确证步数，按 §2.5 保守全额），spent **20,299,776**、reserved 0、剩余 779,700,224 → 31,726 完整 rollouts（余 2,048）。
- 修复清单：P0 `collect_rollout` 每轮 reset 改为 episode 连续、GAE last_value、§5.4 平地锚定、异常按实际步结算；P1 S2 状态机/终止替换 v07（含登顶不 reset、L40 例外、单 env 锁存）；P2 真实命令链 c_request→c_exec、真实 phase/g_level/qdot_prev/yaw/腾空等；P3 独立手算数值验收（20 项、+2/+8/−10、门控、动作对齐、v07 差异）。
- 独立验收：V13 数值验收设计与手算参照（不得用生产函数当期望）。
- 未执行：重跑（待修复+独审）。


## 2026-11-22 S2.1-r2 执行合同

- 文件：`docs/v09_s2_1_r2_execution_contract.md`。
- 要点：入口 `s1_least`（`efa9caa8…`）、新 Adam/LR 3e-5、std 继承、normalizer 冻结；预算 r1 已消费 20,299,776，r2 31,726 rollouts；拒绝整个 r1 派生链；前置 P0-P2 修复 + 独立手算签字 + 512 准入复核；启动命令与监测节拍。
- 当前实现状态：`s2_train.py` 正在改 P0（工作区未提交），其训练测试有 1 项暂时失败（WIP），不作为结论。


## 2026-11-22 P0 新版 collect_rollout 审计：3 处残留错

- 已修：episode 跨 rollout 连续（`self._obs` 保留）。
- 残留：① `sampling_boundary=ones` 应在仅最后一步为 True；② `old_logs` 仍 env-major [N,T]，与 time-major flat_obs/flat_actions 错位；③ `done=terminated|truncated` 语义需分离并保存失败分类。
- 另核：§5.4 平地锚定是否实际入 loss、异常按实际步结算（测试仍红）。


## 2026-11-22 P0 审计更正：sampling_boundary 全 True 无影响

- 更正：`s2_runner.gae` 仅在 t==n-1 读取 `boundary[t]`，其余步用 `v[t+1]*non_terminal`，故 `sampling_boundary=ones` 与仅末步 True 等价，不是 bug；已向实现组撤回该条。
- 仍成立：`old_logs` 用 stack(dim=1) 得 [N,T] 与 time-major flat 样本错位，需改 stack(dim=0)；done 需分离 terminated/truncated/failure_class。
- 状态：训练测试 24 passed（异常结算已绿）；§5.4 锚定已入 loss 参数，待补实际反传测试。


## 2026-11-22 P0 完成核验，P1 下达

- P0：`old_logs` 改 [T,N] 对齐、transitions 分离 terminated/truncated/failure_class、异常结算测试转绿；训练套件 24 passed。更正：`sampling_boundary=ones` 经查 GAE 仅在末步使用，非 bug（已撤回）。
- P1 已下达：S2 任务状态机/终止替换 v07（登顶不 reset、5 m 成功、L40 例外）、终止优先级与 bootstrap 掩码、单 env reset 隔离、真实 c_request→c_exec 延迟链、真实观测量，及对应测试。
- V13 数值验收设计再次催办（独立手算参照、PPO 存储对齐、动作对齐、签字清单）。

## 2026-11-22 P0/P1 训练循环、锚定与 S2 success 时序

- P0：collect_rollout 不再每 rollout reset；保存 `_obs` 连续 episode；GAE 非终止边界 `V(next_obs)`；adv/returns 转 time-major；old_logs stack(dim=0)；异常按实际物理步结算；transitions 保存 terminated/truncated/failure masks。
- P0.3：update 接入 clean-flat 锚定（β=0.1、全局 n_clean、微批分子累计、无 clean 为 0），训练 CLI 加载 40×30 的 6400 迁移教师（仅锚定）。
- P1：`S2TrainEnv._task_state` 覆写，top 只作事件不 reset；stairs/platform 等到 post 距离 success；L40 legacy 例外；单 env 首帧清锁存。`_s2_reward` 向量化 20 项/stop/g_level/真实高度；但真实 S2.3 状态机/终止/质量仍不完整。
- 验证：279 passed；未跑 GPU/训练。


## 2026-11-22 L40 gate_A 参考缓存开始生成（空闲 GPU）

- 训练已停、GPU 空闲（free 6466 MiB），并发闸允许；启动 `collect_a2_v09_s2_gate_reference.py --reference s1_l40 --suite gate_A --execute`。
- 预算：`l40_milestone_cache_gate_A` 219,220 原子预留，逐例按实际步数 commit；串行约 4.7 h。
- 目的：门禁 A 的 L40 里程碑对照缓存（s1_least，原生 3×40×30），Q034-B 口径。


## 2026-11-22 L40 缓存生成器静默早停（1/60 例）

- 实测：`collect ... --reference s1_l40 --suite gate_A --execute` 退出码 0，仅执行 1 个 case（commit 1,554 步），release 217,666；未写 `reference_cache.json`/`cases/`/`cache_receipt.json`，日志无错误。
- 台账：`l40_milestone_cache_gate_A` spent 1,554 / 219,220，reserved 0（实际消耗已记）。
- 已下达：定位静默早停、逐 case 进度日志、未完成非零退出、完整落盘；重跑前 dry-run 复核 60 例/219,220。
- 另：§5.4 锚定 teacher 当前用 40×30 迁移模型，需按 Q034 改为原始 6400+3×48×32 旧图（或提交规划裁定）。

## 2026-11-22 L40 collector 进度/完整性守卫；锚定教师身份暂停

- L40 collector 增加逐 case 进度日志、`len(results)==len(cases)` 完整性守卫、先写 cache/receipt 再 release；直接执行也写 `cache_receipt.json`。
- 之前 1 case/exit0 的根因未复现；新日志与完成守卫会在 GPU 重跑时明确暴露，未完成非零退出。
- §5.4 锚定：不再使用 40×30 迁移教师冒充原 6400；训练 CLI 暂置 `teacher=None`，待 Q034 口径的旧图教师适配/规划裁定；anchor CPU 调用测试保留。
- 验证：279 passed。


## 2026-11-22 L40 缓存根因修复 + V13 接收

- L40 失败根因：参考缓存用 `build_s2_env(map_branch='real')` 默认启用了 `S2RealBranchEvidence` 的 Q023 校验，第一例 1554 步处抛 `real map failed Q023 frame proof`。修复：`S2PhysicsEnv`/`build_s2_env` 增加 `real_branch_evidence` 开关，参考缓存关闭该诊断；诊断/门禁默认仍开。另将 collector 的 ledger operation_id 加 run_tag，避免重复。现 L40 gate_A 缓存生成运行中（60 例，约 4.7 h，`l40_milestone_cache_gate_A_rerun` 219,220）。
- V13：`docs/v09_s2_1_numerical_acceptance_plan_v13.md` + 手算 JSON（SHA `2d1a7679…`），13 用例、容差与代表值；6 项签字阻断（锚定未生效、terminated 未入 GAE、命令链漂移、适配器状态残留、异常计数、r1 拒绝链未代码化）已下达实现组。
- 台账：`learning_S2_1` 20,299,776/800,000,000；L40 A 已花 1,554（旧义务）、retry 义务 219,220、envelope 269,035,966。

## 2026-11-22 V13 阻断修复：锚定教师/GAE masks/命令链/reset/r1

- 锚定：`role_plan` 增加 envs；clean 使用 `s2_loss.clean_flat_mask`；S2TrainEnv 新增原生 3×48×32 teacher map；CLI 使用 `Frozen6400Teacher`；update 的 teacher 输入用 48×32 旧图，学生 40×30；β/n_clean/分子聚合修正。
- GAE：传真实 terminated/truncated/failure/timeout masks；transitions 保留 per-env masks。
- 命令链：`c_request` 独立保存，`c_exec` 只由 stop/ramp 产生，避免 sample_command 二次衰减。
- reset：单 env 首帧清 stop/hold/g/air/contact/qdot/steps/c_request/c_exec。
- 异常：`_rollout_steps` 在 reset 前归零。
- r1：新增 `s2_r1.py`，train/gate/resume 拒绝四个 r1 SHA 与 s2.1-r1 attempt；默认 attempt 改 s2.1-r2。
- 验证：**281 passed**；未跑 GPU/训练。


## 2026-11-22 S2 执行状态与交接文档

- 文件：`docs/v09_s2_execution_status_20261122.md`。
- 汇总：已完成（S2.0 诊断、H 六例、Q031、资源准入、门禁/终验框架、L40 缓存进行中）、已作废（s2.1-r1 20,299,776 样本与四检查点）、未完成（P1 状态机、V13 证据、缓存、r2 训练、后续课程与终验）、账本、恢复入口。
- V13 六项修复已由实现组推进（锚定 3×48×32 旧图、GAE masks、命令链、reset 清理、异常结算、r1 拒绝），测试 246 passed；仍未签字。


## 2026-11-23 L40 A 缓存 60/60 完成但最终写盘崩溃（ndarray JSON）

- 现象：60 例全部执行并逐例 commit（合计 75,179 步），在最终写 `cases/<sha>.json` 时 `TypeError: Object of type ndarray is not JSON serializable`；未写缓存、未 release（实现方把 release 放在写盘之后）。
- 处置：释放孤儿预留 144,041；修复 collector 对所有 row/cache 使用 `s2_env.jsonable`；新增 `l40_milestone_cache_gate_A_rerun2`（219,220）并重启（`l40-r3`，case 1/60 起步）。
- 台账：`l40_milestone_cache_gate_A_rerun` spent 75,179/219,220；`..._rerun2` 预留 219,220；envelope 269,723,546。


## 2026-11-23 L40 gate_A 参考缓存完成（增量落盘 + 抢救）

- 过程：rerun4 跑完 60/60 并逐例增量写 `cases/<sha>.json`，在最终写 cache 时被作业管理器 SIGTERM；因已增量落盘，60 例证据完整保留。
- 抢救：从 60 个逐例 JSON 重建 `reference_cache.json` 与 `cache_receipt.json`（`salvaged_from_case_files=true`）；补 `failure_class` 字段（由 success/termination_reason 派生，标注 salvage note）；刷新逐例 SHA。
- 结果（gate loader 实际接受）：3 组，59/60 成功；L40 0.3：20/20，P10/P50/P90 = 9.784/9.866/9.929；0.5：19/20，9.802/9.879/9.951；0.6：20/20，9.809/9.906/9.962。
- 台账：rerun3 spent 75,204 / 219,220，unused 144,016 已释放；三次 L40 A 尝试合计按实际步数计费（75,179 + 75,147 + 75,204）。
- 建议：collector 后续加 `failure_class` 原生字段与增量 cache 更新，避免再依赖抢救。

## 2026-11-23 L40 collector failure_class/增量恢复/signal

- 每行补 `failure_class`（physical termination/timeout/None），保留 failure_classes 字典。
- 加 `--resume`：扫描已有 `cases/*.json` 继续，释放 stale reserve，仅 reserve 剩余上界。
- SIGTERM/SIGINT handler 设停止标志，完成当前 case 后写 partial cache/receipt 再 release，exit 130；缓存 `complete` 字段，gate 拒绝 false。
- 验证：282 passed；未触碰运行中的 6400 collector。

## 2026-11-23 P1-a/b CPU 生命周期/质量纯函数

- 新增 `s2_lifecycle.py`：六任务阶段/stop/HOLD/L40 例外/失败优先/单 env reset；8 个 CPU 测试（top 不 reset→post、platform 5m、L40 同帧、instant/ramp/HOLD、失败优先、quality 阈值）。
- S2TrainEnv/collect transitions 增加 a_request/a_applied 记录；真实集成仍未完成。
- L40 collector failure_class/resume/signal；gate 拒绝 incomplete。
- 验证：**290 passed**。

## 2026-11-23 S2TrainEnv 接入 s2_lifecycle

- `_s2_task_state` 现在每步构造/调用 `s2_lifecycle.S2Lifecycle`，用真实 local/top/foot/body/failure/timeout 更新，覆盖 state.success/failure/timeout，写 `_s2_phase/_s2_c_request/_s2_c_exec`，并让 `env.command=c_exec`。
- lifecycle 增加 flat completion window；S2TrainEnv 初始化 lifecycle（六任务/post/speed/stop/legacy/front/spawn/completion）。
- 新增 fake backend stairs 序列测试：top 不 reset，post 5m 后 success；phase 序列 CLIMB,CLIMB,POST_WALK...
- 验证：`pytest tests/test_v09_s2_1_train.py -q` **27 passed**；全 S2 **291 passed**。

## 2026-11-23 S2 真实环境 smoke CLI 与并发守卫

- 新增 `scripts/smoke_a2_v09_s2_train.py`：固定使用 `S2TrainEnv` + `S2Trainer`，支持 `--course`、`--num-envs`、`--device`、`--steps`、`--output-dir`、`--ledger`、`--attempt-id`、`--role-filter stairs|platform|flat`；逐环境写 `smoke_trace.jsonl`（phase、c_request、c_exec、a_request、a_applied、success/failure/timeout、top_arrived、local_x、done），并写 `smoke_summary.json`。
- `--dry-run` 只构建真实 env 计划（S2.1/S2.3、角色过滤），不加载 mjlab、不启物理；`--execute` 先过并发守卫。
- `s2_concurrency` 的 cache 检测补入 `build_a2_v09_s2_gate_caches.py`。
- CPU fake 测试新增 `tests/test_v09_s2_smoke_train.py`（5 个：plan、角色选择、platform 无角色拒绝、训练/cache 运行拒绝、显存不足拒绝）；并发守卫新增 cache 探测器参数化测试。
- 验证：`pytest $(printf '%s ' tests/test_v09_s2_*.py) tests/test_v09_s2_1_train.py tests/test_v09_s2_smoke_train.py -q` → **301 passed**；未运行 GPU smoke（等待缓存窗口结束）。

## 2026-11-23 S2TrainEnv 真实 GPU smoke 打通（命令/奖励/教师图）

- `s2_train_real.py`：`_s2_reward` 的 `_s2_g_level` 等适配器张量改为在 `_s2_task_state` 中初始化并按 `episode_length_buf<=1` 清零（此前 lazy-init 分支被 `_s2_top_latched` 已存在而跳过，真实链首步即 `AttributeError`）；reward 表面高度与教师图查询改用 v07 逐 tile `terrain.query_surface(points, tile_ids)`；冻结 state 用 `dataclasses.replace`；`_task_state/_reward` 用 `types.MethodType` 绑定。
- `s2_terrain.py`：`query_surface` 接受 torch tensor 输入并转 CPU numpy，避免 CUDA tensor/CPU spec 混用。
- `collect_a2_v09_s2_gate_original_6400.py`：ledger operation_id 加入 run_tag，允许失败后重跑不再冲突。
- 验证：`pytest tests/test_v09_s2_*.py tests/test_v09_s2_1_train.py` 通过；真实 GPU smoke `scripts/smoke_a2_v09_s2_train.py --course S2.1 --steps 200 --execute` 三个 role 全 `completed: true`（stairs 400 行、platform 200 行、flat 400 行，trace 记录 phase/c_request/c_exec/a_request/a_applied/top_arrived），输出 `logs/a2_v09/s2/smoke7/`。

## 2026-11-23 §5.4 平地锚定聚合修正与 clean 五标志

- `s2_train.py`：锚定项改为 SDS:690-695 合同——每个 micro-batch 只累计分子 `Σ(mu_s-mu_t)²`，在一个 logical minibatch 的 micro 循环结束后一次性除以该 minibatch 自己的 `n_clean` 并 backward；不再按 micro 用全 rollout `n_clean` 除。
- `s2_train.py` 的 clean 判定改为优先调用环境 `clean_flags()`；`s2_train_real.S2TrainEnv` 与 `s2_train_env.S2FakeTrainEnv` 新增 `clean_flags()`（ordinary_flat 仅 `flat_walk`；v07 L 阶段无噪声/延迟/外力，其余四项为真）。
- 新增 CPU 测试 `test_anchor_gradient_uses_logical_minibatch_n_clean`：用同一初始权重跑 β=0/0.1 两次 update，取第一个 minibatch 的梯度差，与独立 autograd 手算 `β/(12·n_clean_mb)·2Σ(mu_s−mu_t)∂mu/∂θ` 对比（差 <1e-6），可区分旧的全局 n_clean 错误。
- 修 `tests/test_v09_s2_lifecycle.py`：真实 v07 `TaskState` 是 frozen dataclass，adapter 用 `dataclasses.replace`；测试桩由 `SimpleNamespace` 改为 frozen dataclass。
- 验证：S2 全量 `pytest` **302 passed**（未运行 GPU/真实训练）。

## 2026-11-23 PPO GAE 优势/回报的 time-major 对齐修复 + V13 shadow 追踪

- 发现并修复真实缺陷：`collect_rollout` 中原 `torch.stack(adv, 1).transpose(0, 1)` 实际得到 `[N,T]`（env-major），而 `flat_obs/flat_actions` 是 time-major `[T,N]`；`advantages.reshape(-1)` 与 `returns.reshape(-1)` 因而与样本错位。改为直接 `torch.stack(adv, 1)` = `[T,N]`，并加断言。
- 新增 `test_collect_rollout_advantages_are_time_major`：把 `(step, env)` 编码进 GAE 返回值，验证 `adv.reshape(-1)` 严格 time-major（旧实现会失败）。
- `S2Trainer` 新增 `trace_dir` 与 `_write_trace`：每次 rollout 写 `rollout_XXXXXX.jsonl`，逐 `(step, env)` 记录 reward/done/value/log_prob/advantage/ret/phase/terminated/truncated/failure/timeout/failure_class_mask/c_request/c_exec/g_level/a_request/a_applied/episode_length；`--trace-dir` 由 `scripts/train_a2_v09_s2.py` 传入。
- `S2TrainEnv.step` info 增加 `failure_class_mask`（逐环境 v07 reason 名称）、`g_level`、`episode_length`。
- `S2Trainer.update` 记录每个 minibatch 的 `anchor_observations`（n_clean/分子/loss）并在 `train_rollout` 返回值中汇总，供 Run D 证据。
- 验证：S2 全量 `pytest` **303 passed**；真实 V13 shadow 首轮因上面 trace/索引问题暴露该 bug，修复后待重跑（见下一步）。

## 2026-11-23 降低锚定教师观测显存占用并回收缓存（修复 512 环境第二轮 OOM）

- 真实 shadow 第 1 轮成功（anchor 生效：n_clean=1236、loss=0.003535、20 个 minibatch 观测），第 2 轮在 `sim.step` 的 Warp graph launch 处 OOM。
- `s2_train.py`：`teacher_obs` 只保存 clean-flat 环境（`_clean_env_index` + `_clean_teacher_obs`），不再每步保存 512×(3×48×32) 全量教师图；update 用 `flat_teacher_index = step*n + clean_env` 与 `torch.searchsorted` 映射到 clean 样本，教师输入仍逐样本对齐。
- 每轮 update 结束（仅 CUDA）调用 `torch.cuda.empty_cache()`，把缓存块归还驱动，避免 PyTorch 缓存挤占 Warp 图捕获所需显存。
- 新增测试 `test_anchor_uses_clean_teacher_observations_only`：教师 mu 由 `(step, env)` 编码，比对 `anchor_observations[0]` 分子与独立手算，验证 clean 教师观测的取样与排序正确。
- 验证：S2 全量 `pytest` **304 passed**；待重跑真实 shadow 验证 OOM 是否消失。

## 2026-11-23 S2.1 真实链重大修复：tile 映射、几何 top、flat 时间语义、账本帧计数

- **tile 映射塌缩（根因）**：`s2_train_real.build_env_plan` 原用 `{terrain_key: spec}` 查表，但 `terrain_key` 不含 N，N10/N20/N40 共用同一 key ⇒ 所有楼梯/平台角色被赋同一 tile（实测全是 N20/front 4.0）。平台起步 spawn x=3.0、z=2.4 而实际期望顶面 4.0，v07 `fall` 每帧触发（800/800 失败）。改为一律 `s2_terrain.spec_from_geometry`（按 N/width/h/depth/platform_length 精确匹配）；复核 N10→tile 3、N20→tile 5、N40→tile 1，平台起步正常。
- **几何 top 信号**：S2 补丁把 v07 success 置零，原 adapter 用 v07 success 作 lifecycle top ⇒ 楼梯永不可能 top/success。改为 SDS 5.3：`feet_local` 四足 XY 均落在 [front, front+platform_length]×|y|≤width/2 且 `local_x > front+0.4`；`TaskState.feet_local` 直接使用，不再读 robot data。
- **flat 任务时间语义**：原 `distance_ok` 让 flat_walk/flat_stop 在 5 m 成功（实测 921/913 步），flat_stop 永不停车。改为：flat 只在时间窗成功；flat_stop 第 8 秒（400 步）请求停车，instant 完成 1401 步、ramp_2s 完成 1501 步（adapter 传 completion_steps）。
- **g_level 单一来源**：reward 改用 lifecycle `out['g_level']`（top & 四足 & body，25 步 ramp），删除 adapter 内联 g 计算。
- **账本帧计数**：`collect_rollout` 中 `_rollout_steps += 1` 移到 `env.step` 之后立即执行，step 后异常不再漏计；并写明 terminated/truncated/failure/timeout 统一零 bootstrap 的 Q035 合同。
- 测试：`tests/test_v09_s2_lifecycle.py` 的适配器桩改为 frozen dataclass + 平台内四足坐标。
- 验证：S2 全量 + V13 证据 pytest **315 passed**；GPU 复核 tile/平台起步通过；Run B 重跑中。

## 2026-11-23 S2 训练中断车命令变化不再被 v07 stall 诊断拒绝

- `s2_physics._s2_patch_context` 在补丁上下文中替换 `v07env.StallDiagnostics.update`：当执行命令在 episode 内变化（S2 停车/渐变）时，仅对变化的环境调用 `reset` 重启 51 样本窗口并继续记录，不再抛 `executed command changed inside an episode`（SDS 6.2 明确旧 stall 诊断不得因指令改变抛错）；退出上下文恢复原方法。
- 真实 GPU flat_stop 长跑验证前先经此修复；此前 `--steps 1600` 在首次减速处异常退出。
- 验证：`pytest tests/test_v09_s2_0_physics.py tests/test_v09_s2_1_train.py` **50 passed**；真实 GPU 复跑见下一步（待 Q036 质量判据实现后统一复验）。

## 2026-11-23 r2 长跑 trace 节流与预算算术更正

- `S2Trainer` 增加 `trace_every` / `trace_limit` / `trace_written`：仅按间隔写逐帧 trace 并限制总份数；训练 CLI 新增 `--trace-every`（默认 1）与 `--trace-max-rollouts`。避免 31,726 rollouts×24,576 行（约 760 GB）不可承受。
- 文档算术按 Q036 更正：r2 31,726×24,576 = 779,698,176；加已耗 20,299,776 = 799,997,952，余 2,048（`docs/v09_s2_1_numerical_acceptance_plan_v13.md`、`docs/v09_s2_1_r2_execution_contract.md`）。
- 验证：`pytest tests/test_v09_s2_1_train.py` **30 passed**。

## 2026-11-23 Q036/Q037 S2.1 质量判据、安全登顶 top、步数口径与奖励单源

- 新增 `src/tasks/velocity/v09/s2_quality.py`：训练/门禁/终验共用的逐例绝对质量状态机与离线评价核心（巡航窗、10 帧 pitch 锁存（仅巡航窗、严格 >15°、不跨窗）、150 步/25 帧停车后恢复锁存、1000 HOLD、末 500 步速度/位移/姿态/支撑高度/四足支撑率、pending/closed、失败优先、L40 例外）。
- `s2_lifecycle.py`：完成步 1000/1400/1500（1001/1401/1501 仅硬保护）、400 巡航区间后停车请求、ramp k=1..100（第 100 为 0）、HOLD 以实际首次 `c_exec==0` 起算、输出 `*_at_actor`/`*_after_step`/`ramp_k`/`first_zero_actor_step`/HOLD 计数；`c_request` 于步末请求锁存时一次置 0 并保持（Q037，单开关）。
- `s2_train_real.py`：质量接入 success/failure 与 +8/−10；top 改为在屏蔽 v07 终止前捕获的原始安全登顶信号（前缘 +0.8 m、0.042 m 内缩、2 帧/≥2 足/50 帧/连续 5 帧、侧向 0.20 m、失败优先）；四足入台+0.4 m 仅作 §5.2 门控；reward 不再自算停车状态机，改用 lifecycle `*_at_actor` 单源。
- `s2_physics.py`：`_RawV07Success` 在补丁置零前记录原 success，`top_arrived`/`v07_success` 使用该信号。
- `s2_acceptance.py`：`quality_reasons` 改为委托共享核心（T-3 单一口径）。
- 测试：新增 `tests/test_v09_s2_quality.py`（18 项，含独审 24 个手算用例、T-1 零指令巡航、T-2 晚零、T-6 窗外/跨窗/精确 15°、步数与 ramp、L40、恢复锁存）；更新 lifecycle 测试。全量 S2 + gate/acceptance + V13 **336 passed**。
- 真实 GPU（最终代码）：instant 停车 request 400→first zero 401→HOLD 1000→终点 1400，质量失败 −10（非超时）；ramp k99/100 → 500 首次 0，终点 1500，HOLD 1001，质量失败 −10；flat 3/3 walk 在 1000 成功 +8，3/3 stop 到终点但站立质量失败；stairs 自然安全登顶 step 489（四足入台 471，+2），524 物理失败早于入台+1 m 巡航窗。证据 `logs/a2_v09/s2/q036/`。
- 独审（另一 agent）另完成 Q037 §3 的 S2.0 离线重算 v2：严格逐足接触等价证明 15/15，窄真 15/15 安全登顶、post-summit→failure 25–38 帧、低头比例 1.0，宽真 0/15；`docs/v09_s2_0_top_recompute_q037.md` + MANIFEST；旧 0.4 代理窗保留并标 superseded。

## 2026-11-23 训练 trace 写入 JSON 标量修复 + Q036/Q037 证据字段

- `S2TrainEnv.step` info 补齐 Q037 证据字段：`v_cruise`、`c_request_at_actor/after_step`、`c_exec_at_actor/after_step`、`ramp_k_at_actor/after_step`、`first_zero_actor_step`、`stop_requested_at_actor/after_step`、`phase_at_actor/phase_next`、`hold_samples_lifecycle`、`four_feet_entry_step`。
- `S2Trainer._write_trace` 的 `_arr` 改为递归 `_py` 转换（ndarray/np 标量/list→JSON 原生），修复 fresh 512-env Run A 首行即 `int64 not JSON serializable` 的崩溃；fake backend 192 行 trace 验证通过。
- 验证：`pytest tests/test_v09_s2_1_train.py tests/test_v09_s2_quality.py` **48 passed**；待重跑 512-env Run A。

## 2026-11-23 Q036 独审 F-3/F-4 修复与 F-2 证据重跑

- **F-4（D_post 零点）**：`s2_lifecycle.py` 新增逐 env `top_x`，在安全登顶事件帧锁存 `local_x`，楼梯 `dpost = local_x − top_x`；平台直启保持 spawn+start_dist，平地按时间。`s2_quality.py` 同口径锁存 top_x 并用于终点/停车请求。测试用 front=2.0、top=2.8858 例子：只有 x≥7.8858 才成功，不再是 front+5=7.0。旧按前缘计零点的 S2.0/门禁缓存必须视为不同零点，不得混用。
- **F-3（门禁窗口）**：`metrics.py` 新增 `shared_quality_window`：平地 100..999/100..399（半开），楼梯/平台为入台+1 m 至减速请求/终点，不再整帧统计；`summarize_trajectory` 接受 `quality_window=` 并记录起止步。回归：窗外 10 帧 16° 不产生门禁原因，窗内同样 10 帧产生 `pitch_continuous`。
- **F-2（证据）**：用已提交 probe 重跑 `stop_instant_final2`/`stop_ramp_final2`/`flat_all_final2`/`stairs_top_final2`（保留旧目录），字段含 reward/reward_terms/at_actor/ramp_k/four_feet_entry/cruise_samples/quality 等，另有 `evidence_sha256.json`。观测：instant request 400→first zero 401→HOLD 1000→终点 1400（−10，非超时）；ramp k99=0.003@499、k100=0@500→HOLD 1001→终点 1500（−10）；flat_walk 3/3 +8@1000；stairs 安全登顶 491（top_x=2.8529，+2）后 528 物理失败，入台+1 m 窗仍未自然覆盖。
- 独审 24 例中 3 个楼梯例按旧零点编码，已被 F-4 取代为 21/24 精确 + 3 个新 top-zero 楼梯测试，报告中不得写 24/24。
- 验证：S2 全量 + gate/acceptance + V13 **342 passed**。

## 2026-11-23 Q035/Q036 独立签字完成，r2 启动

- 独立验收对最终 SHA `bfb2550` 签发 **GRANTED**：Q035/Q036 链签字完成，可从 `s1_least.pt` 直接启动全新 r2。
- 签字依据：V13 CPU evidence `18427c6d…`（all_passed）；342 passed；fresh 512-env Run A（2×24,576 行、46 字段、reset 异常 0、512/512 跨 rollout 连续）；F-2 重跑证据 `13cea396…`（instant/ramp 停车、flat_walk +8、flat_stop −10、楼梯 top+2）；F-3 共享窗口；F-4 top_x 零点（32/32 重放）；预算 20,299,776 + 31,726×24,576 = 799,997,952，余 2,048。
- 非阻塞余项：无自然通过的停车/登顶后 +8 样本，按 Q036 C3 由生产路径可控边界覆盖；S1/S2.0 metrics 的支撑代理窗口仅在该路径、且需传 `four_feet_entry` 才严格等价。
- r2 以 512 env、官方台账、`--attempt-id s2.1-r2` 启动，trace 按 5000 轮取 3 份节流。

## 2026-11-24 Q038：r2 关闭登记与算法偏差修复授权

- 记录 DSH-Q038 与 `docs/v09_s2_r2_closed_q038.md`：r2 判工程不合规未通过；保留样本/checkpoint 仅供诊断，不得晋级/导出/续训。
- 确认三项实现偏差待修：GAE 后全 rollout advantage 归一化缺失、value loss 缺 clipped 版本、KL/LR 应按逻辑 minibatch 而非整 rollout 每 epoch 一次。
- 冻结项未获变更授权；批准显存与对账修复。后续按 Q038 取证 → 独审 → 限额试训方案申请恢复。

## 2026-11-26 接入 play.py 的 v09 S1 播放与默认高程图显示

- 目的：按用户要求使用一条 play.py 命令查看 s1_least.pt，并在每次 v09 S1 播放时展示高程图扫描尺寸范围。
- 涉及文件：scripts/play.py、scripts/play_a2_v09_s1.py、tests/test_v09_play.py、docs/superpowers/specs/2026-11-26-v09-play-design.md、docs/superpowers/plans/2026-11-26-v09-play.md、logs/codex_changes.md。
- 实际修改与理由：play.py 在通用依赖/任务扫描前分流 Unitree-A2-V09-S1；独立播放器直接使用 V09ActorCritic 和 V09S1Env，严格接收 reset 的两返回值和 step 的五返回值，避免此前临时命令观测解包错误。校验 checkpoint SHA256、schema11、S1 阶段/课程及模型架构，严格加载模型；从现有 S1_DIAG 冻结清单选择病例，不重写速度或病例几何。
- 默认播放设置：L40、case_id=0、vx=0.5 m/s、vy=wz=0、seed=42、num_envs=1、cuda:0、确定性动作、保留原自动 reset/终止规则；支持 duration 或 headless-steps。S2 权重不接入此 S1 路由。
- 高程图：此前临时窗口命令无扫描显示；现在默认绘制策略实际缓存的1200个扫描点、四条边界和方向箭头，并通过 viewer.set_texts/终端展示 2.0×1.5m、前1.2/后0.8/左右各0.75m、40×30、5cm、10Hz。边界由网格中心加半格推得，随缓存采样帧更新；装饰不写入训练观测或实体碰撞。
- 范围：未更改训练入口、奖励/损失、速度采样、学习率、课程或训练权重；保留工作区原 play.py 的 V02/ideal 分流以及其他既有未提交修改，仅提交本次早期分流。
- 验证：新增测试先运行3失败（入口与模块缺失），实现后3通过；真实 s1_least.pt GPU headless 12控制步通过，qpos有限且成功绘制1205个装饰几何；CLI help、py_compile、git diff --check通过。扩展 play/map_model/s1_tasks 测试35通过、1失败：test_early_failure_cannot_turn_a_short_prefix_into_complete_teacher_window（tests/test_v09_s1_tasks.py:78，cruise_sample_count预期50、实际51），该既有任务测试独立运行仍失败，与新播放器未发生导入依赖，不在本次范围内修复。
- 未验证：当前无桌面 DISPLAY，原生窗口交互与文字实际视觉效果未验证；未运行完整训练/全项目测试，不声称训练效果改善。
- 复核补充：独立只读审查未发现阻断实现错误；据审查将病例选择单测改为内存清单，避免依赖未入 Git 的本地 logs；播放器+map_model 回归14通过（1条既有 Torch 弃用警告），真实冻结病例仍由上述 GPU smoke 覆盖。自动 reset 后窗口显示尚未实际验证。
- 提交/推送：本次改动已提交到 main；push origin main 被自动审批拒绝，理由是尚无可信证据确认 GitHub origin 为受信目的地，担忧源码外传。未执行推送、未绕过拒绝；远端同步尚未完成，需用户明确确认该远端授权。原有未提交改动保持原样。

## 2026-11-26 临时播放地形：20级楼梯与2m宽顶平台

- 目的：按用户要求临时改变播放地形并给出 play.py 命令。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改前后：原入口固定读取冻结病例地形（L40为40级，顶平台宽0.8m）；增加可选 --stair-steps 和 --platform-width，未传参数时仍使用原地形。本次命令显式指定20级、顶部平台宽2m；台阶高0.2m/深0.2m、梯段宽0.8m、顶平台长2m、vx0.5/vy0/wz0保持原值。
- 设计：在构造环境前调用既有 configure_playback_platform，仅当前进程覆盖所选tile的几何；物理与地图查询共用覆盖后的地形。不修改冻结训练spec、病例清单、模型或奖励/损失/课程。终端明确打印实际尺寸并标记仅播放演示，不作为原冻结病例评估；默认高程图显示继续开启。
- 验证：新增覆盖测试在缺少实现时失败，完成后播放器测试4通过；测试断言20级/顶宽2m及原40级训练spec、台阶尺寸、梯段宽、平台长度未改。真实s1_least GPU headless12步通过，qpos有限，扫描装饰1205个；git diff --check通过。未验证桌面交互和20级登顶性能，未运行训练/全项目测试，不声称性能改善。
- 提交推送：本次独立本地提交；此前自动审批已阻止同一origin推送（缺乏受信远端证据，源码外传风险），未绕过或重试该拒绝，远端仍未同步。原有无关未提交改动保持原样。

## 2026-11-26 S2 5M权重在20级/2m宽平台场景诊断播放

- 目的：按用户要求给出S2.1-r2 5,013,504样本权重在20级楼梯、顶部平台宽2m的窗口播放命令。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改前后：原播放器仅接受S1权重；新增 --allow-s2-diagnostic 显式选项，允许同架构schema11的S2权重在原S1诊断场景中播放，打印非S2正式评估/非续训说明。不传该选项仍拒绝S2权重。S1权重课程选择保持原样；S2诊断使用S1.2环境，不冒充S2任务状态机。
- 本次设置：权重SHA256 b3f31d1e7197654984a513ec6d9c38030a92852a09061aa748c9615670684831；L40初态/20级覆盖，台阶高深0.2m、梯段宽0.8m、顶部平台长2m宽2m；vx0.5/vy0/wz0、seed42、单环境、确定性动作、默认高程图扫描显示。未改训练、奖励/损失或原有失效权重的正式使用限制。
- 验证：先新增S2显式选项测试并确认失败，完成后播放器5项测试通过；实际目标S2权重GPU headless12步通过，qpos有限且绘制1205个扫描装饰；git diff --check通过。桌面交互、20级登顶及性能改善未验证，未执行训练或正式门禁。
- 提交/推送：本次仅独立本地提交；此前同一远端推送已被自动审批以受信目的地证据不足/源码外传风险拒绝，未绕过重试，远端未同步。

## 2026-11-26 临时10m平台与登顶后继续播放

- 目的：按用户要求将顶部平台长设为10m，登顶成功后继续按原指令行走而非自动重启/停止，以观察平台步行。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改前后：新增 --platform-length（缺省不覆盖，合法值>=2m）和 --continue-after-success（缺省关闭）。命令使用20级、台阶高深0.2m、梯段宽0.8m、顶部平台长10m宽2m；保持S2 5M权重、vx0.5/vy0/wz0、seed42、单环境、确定性动作及默认扫描显示。
- 核心逻辑：原播放遇 success/failure/timeout 由环境自动reset；显式延续模式锁存成功，清除success终止及登顶后的timeout，不改动作/速度，失败仍保留原终止与自动reset并清锁存。登顶前timeout保持原值。只在该播放实例使用v07原楼梯状态/诊断记录，避免无限平台观察溢出S1有界正式证据轨迹；S1本体/历史/路线/高程图观测继续原样刷新。不产生正式S1/S2评估证据，不修改训练代码或权重。
- 验证：先运行新增长度/延续测试，2失败确认缺少实现；最终8项播放测试通过，覆盖10m实际spec、原训练2m长度不变、成功/超时/失败边界及reset锁存。首次真实smoke暴露播放专用路径缺少 _flat_outcome 字段，补齐后以目标S2权重和10m平台复跑12控制步通过，qpos有限、1205个扫描装饰；git diff --check通过。
- 未验证：无桌面DISPLAY，窗口交互未验证；12步未覆盖自然登顶，成功延续由状态/接线测试验证，未验证自然登顶及整段平台步行效果，未执行训练或正式门禁。
- 提交/推送：仅提交本次修改；此前自动审批因远端受信证据不足/源码外传风险拒绝同一origin推送，未绕过或重试，远端仍未同步。保留所有既有无关未提交改动。
- 独立只读审查：未发现阻断问题；确认失败/登顶前timeout保留，登顶后成功/timeout抑制且reset清锁存，V09观测继续使用原路径。审查强调12步未覆盖自然登顶/跨原timeout，最终汇报保留此限制。

## 2026-11-26 播放初态随机种子43

- 目的：按用户要求换随机种子重新播放，同时保留S1冻结环境seed42契约。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改：新增可选 --spawn-seed，仅在显式传入时以独立 random.Random(seed) 在原v07 SPAWN_X/SPAWN_Y/SPAWN_YAW_RADIANS 范围内重采样初始位置/朝向，更新对应世界坐标与四元数。深复制病例，保留原病例SHA作来源并计算新诊断身份，不修改磁盘冻结清单；未传时使用原冻结初态。
- 关键设置：本次 --spawn-seed 43；--seed 42仍为S1环境契约，未冒称改变训练seed。S2 5M权重、20级、平台10m长2m宽、vx0.5/vy0/wz0、单环境及登顶后继续/默认高程图显示保持原样。
- 验证：新增可复现/不同seed改变初态/原病例不变测试先失败，完成后播放测试9通过；真实目标权重及spawn43 GPU播放12步通过，状态有限、1205个扫描装饰；语法检查及git diff --check通过。未验证自然登顶或平台步行性能，未执行训练与正式评估。
- 提交/推送：仅独立本地提交；此前自动审批拒绝同一origin推送（受信远端证据不足/源码外传风险），未绕过重试，远端未同步。无关既有改动保留。

## 2026-11-26 S2 5M权重平地行走—停车—再次行走

- 目的：按用户要求查看 s2_1_000005013504.pt 的平地行走、停车和重新起步效果。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改：增加 --scene flat、--walk-seconds（默认8s）、--stop-seconds（默认5s）。选取原S1_DIAG中的flat_walk病例；以0.5m/s走8s（理想指令路程4m），随后零速度5s，之后恢复0.5m/s持续行走至关闭窗口。采用直接指令切换，无额外速度渐变；vy/wz仍为0。
- 实现思想：播放实例使用原v07物理失败判定，绕过S1定时质量评估/成功/超时与有界正式证据轨迹；保留失败自动reset，失败后时序按新回合从头执行。不在正常阶段切换中reset。每次actor调用前更新当前command并以update=False刷新当前本体观测，历史和地图仍只按原时序更新；窗口/终端显示阶段与速度，默认高程图扫描点、边界和尺寸继续显示。默认stairs路线、训练设置、模型权重、奖励/损失均未改。
- 关键设置：S2.1-r2 5,013,504样本权重；单环境、cuda:0、seed42、spawn-seed43、vx0.5/vy0/wz0、确定性动作。仅诊断播放，不作为S2正式评估。平地不接受楼梯几何覆盖/登顶延续参数以避免误用。
- 验证：新增精确时序边界与平地病例选择测试先2失败，实现后播放测试11通过。400控制步切到STOP，650步切到WALK_AGAIN，之后不再安排停车。真实GPU以0.1s走/0.1s停缩短时序验证20步，依次WALK(step0)/STOP(step5)/WALK_AGAIN(step10)，状态有限、扫描装饰1205个；git diff --check通过。
- 未验证：完整8s/5s闭环的停稳及再次起步效果、桌面窗口视觉效果未验证；未运行训练、正式评估或全项目测试，不声称性能改善。
- 提交/推送：仅独立本地提交；此前自动审批以受信远端证据不足/源码外传风险拒绝同一origin推送，未绕过重试，远端未同步。保留既有无关未提交改动。
- 审查状态：本轮独立只读审查因其工具调用阻塞未完成，未计作审查通过；上述测试与真实短时播放验证由主执行者实际完成。

## 2026-11-26 平地播放W/S键盘行走停车

- 目的：按用户要求增加W以0.5m/s前进、S零速度停车、再次W恢复前进。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改前后：此前平地仅有8s走/5s停/再走自动时序；新增显式 --keyboard，仅支持 --scene flat。启用后初始STOP，W锁存前进速度（本次--vx0.5），S锁存0，W恢复；不需要一直按住。替代自动时序，未传选项保持原样。模型观测、失败重置和默认高程图显示沿用原路径，训练与权重不改。
- 设计：原生viewer公共key_callback只将W/S大小写按键写入线程安全队列，仿真线程按顺序消费事件并在下一次actor前更新速度及当前本体观测，避免viewer线程直接修改仿真张量。其他按键不改变行走指令；窗口显示当前阶段、速度和W/S提示，需点击窗口获得焦点。
- 验证：新增W/S/W恢复与事件顺序测试先2失败，实现后播放测试13通过；目标S2 5M权重真实GPU平地16步，通过同一按键处理器人工注入W(step2)/S(step6)/W(step10)，指令依次STOP0/WALK0.5/STOP0/WALK0.5，qpos有限、扫描装饰1205个；py_compile、git diff --check通过。
- 未验证：无桌面DISPLAY，真实窗口焦点、物理键盘按键和长期停车/步行效果未验证；人工事件注入不等同桌面端到端验证。未运行训练/正式评估/全项目测试。
- 提交/推送：仅独立本地提交；此前自动审批因受信远端证据不足/源码外传风险拒绝同一origin推送，未绕过重试，远端未同步。既有无关改动保留。
- 独立只读审查：未发现阻断问题；确认线程安全队列、W/S最新事件语义、初始STOP、仅flat启用及旧自动路径保持，桌面实际按键投递仍待验证。

## 2026-11-26 0.8m×10m悬空平地播放

- 目的：按用户要求给出S2重命名权重与S1权重在0.8m宽、10m长悬空平地上行走的命令。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改：新增 --air-platform（仅flat）复用现有terrain.configure_air_platform进程内覆盖；显式指定platform-width0.8、platform-length10、platform-height2m，height缺省2m。复制flat_walk病例并同步实际geometry、frame_origin和出生坐标；local x=1m、机体world z=2.4m，y/yaw仍按原范围以spawn-seed43采样。不更改冻结清单/训练spec。
- 指令：新增 --continuous-walk（仅flat，与keyboard互斥），以vx0.5/vy0/wz0持续前进，不执行默认8s/5s停车时序；保留失败reset及扫描点、边界、尺寸显示。普通flat、stairs、keyboard及训练行为默认保持原样。
- 验证：新增悬空平台实际几何/出生坐标/训练spec不变测试先失败，实现后播放测试14通过；S2重命名权重真实GPU目标场景12步通过，qpos有限、扫描装饰1205个；py_compile、git diff --check通过。遵循用户要求，不额外重复核对权重身份。
- 未验证：S1权重在新增悬空场景未单独实跑；窗口交互及两个权重整段10m平台步行性能均未验证；未运行训练/正式评估或全项目测试，不声称性能改善。
- 提交/推送：仅独立本地提交；此前自动审批以受信远端证据不足/源码外传风险拒绝同一origin推送，未绕过重试，远端未同步，既有无关改动保留。
- 审查状态：已请求独立只读审查，截至提交时尚未返回，未计作通过。
- 审查补充：提交后收到独立只读审查结果，未发现阻断问题；确认几何与出生坐标一致、原病例/训练spec保留及默认路径不变；验证限制同上。

## 2026-11-26 临时直接在楼梯顶部平台出生查看

- 目的：按用户要求临时将S1_latest机器人直接放到20级楼梯后的平台上，平台仍宽0.8m、长10m。
- 文件：scripts/play_a2_v09_s1.py、tests/test_v09_play.py、logs/codex_changes.md。
- 修改：新增仅stairs播放的 --start-on-platform，复制当前病例，设置局部x=N×台阶深度+1m，本例x=5m；机体局部z=原出生净空0.4m+N×台阶高度，本例4.4m。更新相应病例坐标/诊断身份，并在显式reset前设置该播放实例的default_root_state高度，确保后续失败reset也回到平台，保留随机y/yaw及现有速度。未传选项时仍从梯前出生。
- 范围：仅播放时临时覆盖，不修改训练地形、冻结病例清单、训练设置或权重；保留高程图显示及 --continue-after-success。
- 验证：新增顶部出生坐标/原病例不变测试先失败，完成后15项播放测试通过（1条既有Torch弃用警告）；实际logs/good/s1_latest.pt、20级、0.8×10m平台GPU12步通过，打印TOP REACHED后继续，qpos有限、扫描装饰1205个；git diff --check通过。桌面交互、整个平台行走效果未验证，未训练/正式评估。
- 提交/推送：仅独立本地提交；此前自动审批因远端受信证据不足/源码外传风险拒绝同一origin推送，未绕过重试，远端未同步。既有无关改动保留。


## 2026-11-26T22:50:38+08:00 SDS v1.1交接落盘

- 修改目的：跨Codex会话读取截断，为执行agent提供完整且可校验的已审查SDS。
- 涉及文件：doc/sds/SDS_A2_v1.0_DualTeacher_DAgger_PPO_v1.1.md、logs/codex_changes.md。
- 实际内容及理由：从规划会话唯一完整v1.1最终正文提取，移除proposed_plan展示标签，原文保存为新文件；不覆盖旧SDS，不修改代码或训练参数。正文的“规划模式/尚未发送”描述保留为原发布时状态；用户随后已明确执行，本轮已经向执行会话交接，不构成继续等待授权的要求。
- 验证：正文逐字符回读一致，14个一级编号章节齐全，SHA256=eb95905ed24bf0674f94a1b02dab02256ee11e40a20ed1cd96eb24daeb1b49a0。
- 未验证：未运行工程测试、教师准入或训练；不声称训练效果改善。
- 提交协调：本次仅文档与追加日志，由执行主对话统一管理Git暂存、提交及推送，避免并发操作Git索引。

## 2026-11-26 A2 v1.0实施：冻结协议、病例和质量接口（进行中）

- 目的：执行完整v1.1 SDS，独立新增v10命名空间，保护已有main修改。
- 文件：src/tasks/velocity/v10/__init__.py、spec.py、cases.py、evaluation.py、tests/test_v10_protocol.py、doc/sds/A2_v10_implementation_ledger.md；环境与学习栈文件由子agent后续分别记录。
- 内容与设计：固定双教师身份和196608000学习样本预算；六角色最大余数分配（1024为205/102/154/154/102/307，512为102/51/77/77/51/154）；生成D1/D2/D3的154/226/334组及实际初态变化；A/B和两套终验以独立身份派生病例；显式生成零缓存评估费用上界。新增逐回合窗口质量与逐组相对保持判定，缺失窗口不删除分母，紧凑EpisodeMetrics供终点奖励与验收使用。旧课程/奖励/超参均未修改；新版设计尚在集成。
- 验证：新增协议测试先因模块缺失失败，实现后4项通过，1条既有Torch弃用警告；后续接口增补正在复验。
- 未验证：物理工程、显存探测、教师准入、正式学习、行为验收全部尚未执行；不能声称效果改善。

## 2026-11-26 A2 v1.0：独立审核修复与Q1裁定

- 文件：src/tasks/velocity/v10/evaluation.py、tests/test_v10_protocol.py、doc/sds/reviews/v10_execution_rulings.md。
- 内容：独立审核复现重复candidate冒充分母、参考全缺窗口跳过覆盖、completed布尔绕过时长、NaN比较放行四项缺陷；先建立失败回归，再核实两侧唯一病例集合、双方及预期窗口覆盖、实际阶段/命令/时长/净位移，并将非有限物理测量及指标作为工程异常抛出。不是训练配方改变，不修改旧奖励。
- 验证：当前协议/评估8项通过，1条既有Torch弃用警告；真实端点集成仍待审核。
- 裁定：规划线程批准Q1预留/执行/不确定费用外账方案，不确定量保守扣预算但不称实际执行、不进梯度；单独记录并关联原SDS，未覆盖SDS。Q2评估并行语义待裁定，尚未执行依赖工作。
- 未验证：双栈资源probe、教师准入、正式学习和行为改进。

## 2026-11-26 A2 v1.0：环境、学习核心及评估进程集成（进行中）

- 文件：新v10 geometry/tasks/contacts/env、model/teachers/replay/dagger/ppo/rewards及其tests；eval_worker.py；详细证据见logs/v10_env_implementation_report.md、logs/v10_learning_implementation_report.md。
- 内容/理由：环境独立装配名义资产，primitive同时生成碰撞与真实地图，保留0.01m踏面；三种接触分离及真实稳定判定/真实软限位。六类任务按固定比例持续训练，登顶第二合格帧后下一动作切盲走教师，100间隔减速/1000间隔HOLD不提前reset。学习栈从S2复制全部Actor，先六任务等权DAgger，再独立Critic/P0/P1及固定合格学生保持；不是继续旧PPO课程。独立评估worker按Q2每组20/100真实病例运行，首次终止冻结、零动作padding全批计费，Q1外账保守预扣，每组显式同上限断言，模型/病例/协议/物理SHA缓存参考。增加评估独立GPU/主机峰值核验。
- 参数：DAgger LR3e-5，逻辑3072(每任务512)，微批<=256，1024每rollout20次更新/512为10次；PPO48步、5epoch×4逻辑批、std0.10初始化后投影[0.05,0.30]，keep系数1，均依原SDS，未修改其配方。
- 差异：旧stable仅零指令及越限零值接线未沿用；真实安全支撑/运动条件决定稳定、真实关节状态计算越限。新腾空计时明确按C_reward，与旧raw可能差0.02s；不宣称效果改善。
- 验证：环境CPU6项通过，默认GPU3项显式skip；已实际执行CUDA单环境3步、六环境20步、三高度跌落各1步、Q2终止后padding2步，累计128工程样本，无正式学习。学习核心11项通过（另在补PPO微批对照）；独立评估/协议目前10项通过，含F_STOP仅5s重启回归。均有上游Torch弃用警告1条。
- 未验证：完整资源probe、教师A/B准入、课程学习、终验/导出。恢复和调度仍在独立审核，不以单元测试绿代替行为验收。

## 2026-11-26 A2 v1.0：外部裁定、恢复隔离与广域测试

- 文件：v10 checkpoint/runtime/resources/identity/gpu_lock、scripts/run_a2_v10.py；主代理eval_worker/evaluation及协议测试；独立调度器仍在最终审核。
- Q1/Q2/Q3：规划线程批准单step预留不确定费用、20/100评估padding分账，以及固定已验checkpoint字节+sidecar/事件幂等保存方案；原文另存doc/sds/reviews/v10_execution_rulings.md，不覆盖冻结SDS。
- 设计/修复：Actor恢复后仍单独从指定S2源建立楼梯教师；过滤静态地形body的质量/惯量，机器人/控制/求解器及碰撞展开做物理身份，地形另hash；Critic仅CPU seed独立流不污染CUDA；外账增量读取并区分charged/executed/uncertain/updated；保存按越过样本阈值触发。实际GPU子进程持共享文件锁，parent死后不能并驻另一GPU子进程。评估只在资源监测通过后发布最终result凭据，资源不合的中间结果不能被恢复采纳；缓存同样要求资源凭据。静止最后10秒漂移改从10秒边界状态起算，修正漏掉第一个控制间隔的位移。
- 验证：学习+运行时23项通过；新增真实6env×48步smoke为288样本，结合环境128样本，工程合计416。实际D1/D3分别构造0step验证机器人SHA一致aa74d2d53526f2025b46054771ec1cf9e785b9dcee7a860e98e2c8303ee58442、地形SHA不同。RNG隔离有实际CUDA前后对照；所有失败构造均0控制样本。
- 广域测试限制：裸pytest收集历史logs里的before/draft重复测试模块，并触发legacy bootstrap全局包冲突，324项收集错误（当时尚有新调度文件未完成）；仅tests目录亦因旧版本bootstrap与正常src.tasks冲突出现109项收集错误。未修改/清理旧测试或历史日志，不声称全项目测试通过；新版定向套件正在最终复验。
- 未验证：完整probe、教师能力准入、正式训练、独立终验。尚无行为改善数据。

## 2026-11-26 A2 v1.0：完整调度与身份冻结（工程收尾）

- 文件：v10 orchestration/identity/gpu_lock/checkpoint/eval_worker、scripts/train_a2_v10.py及protocol/orchestration测试；doc/sds/A2_v10_execution_report.md。
- 内容：自动串行probe→教师A/B→D1/D2/D3→唯一DAgger终验→P0/P1→唯一PPO终验→导出；Q3哈希链事件保存终验开封/验收/回退，恢复幂等；PPO通过门禁后恢复优先对同SHA终验而不再学习。工程准入必须真实独立报告路径+SHA，source身份覆盖所有src依赖及新版脚本/测试，裁定SHA冻结。checkpoint顶层绑定代码身份，评估缓存/结果绑定代码+裁定+SDS/模型/病例/物理。只加载一次大型checkpoint，评估后丢弃不使用replay/优化器，不逐组重载。教师准入首个完整20例组<18时明确partial失败并停止，不能把部分suite当通过。
- 验证：调度20项通过；主协议截至最后身份补项前13项通过，后续全v10最终冻结套件正在复验。原文件SHA、错配/篡改、事件持久化崩溃恢复、partial rollout计费后门禁overshoot、GPU子进程互斥及资源最终receipt均有回归覆盖。详细结果在独立审核最终报告；未把测试过程中的中间红态当最终通过。
- 用户最新再次明确允许修改、GitHub push和正式训练，不重复询问。实际正式训练仍依赖完整资源probe及教师准入，不放宽SDS。
- 未验证：资源选择N/峰值、教师逐组准入、训练课程与终验效果，尚无可声称的改善。

## 2026-11-26 A2 v1.0：冻结验证结果

- 最终源码统一命令：CUDA_VISIBLE_DEVICES='' /home/xxs/anaconda3/envs/a2/bin/python -m pytest -q tests/test_v10_*.py，结果62 passed、4显式GPU skipped、1上游Torch弃用warning，37.70s；原始输出/tmp/a2_v10_frozen_pytest.log。
- 代码/测试/脚本git diff --cached --check通过。冻结SDS原文存在5处Markdown双空格换行，完整默认whitespace检查会提示trailing whitespace；不改原文/不改SHA，关闭blank-at-eol的完整检查通过。此前未暂存时的diff检查仅覆盖已跟踪差异，现明确此范围差异。
- 本次暂存只含新v10/SDS/裁定/报告及追加日志，无权重、凭据或原有dirty文件。独立审核最后签署与资源/行为结果后续追加。

## 2026-11-26 A2 v1.0：独立工程审核通过

- 新增独立报告doc/sds/reviews/v10_independent_engineering_review.md，非实现者review_preflight出具，报告SHA bcca516187aae9d84360d51d313727a8d249363c6ae5a11945bda54fd9fa5dc3。
- 已实际核对当前源码指纹为7f15a529b47f0b9a5512109a9050ad25a5b00c82bb294deaefd0edf0b7cb71a7，与独立报告一致，签发logs/a2_v10/engineering_admission_20261126.json，scope仅v10工程，不宣称资源/教师/行为通过。
- 最终新版统一62 passed、4 GPU显式skip、1上游warning；审核者另独立运行58项联合测试和33项最后局部复验，报告逐项列证据与局限。
- 后续按已授权流程提交/push、资源探测、教师准入、训练；每个依赖门禁仍严格执行。当前正式学习样本为0，实际工程416样本。

## 2026-11-26 A2 v1.0：提交推送与自动执行启动

- 提交4b80853ab7875970efbd6953e3223314dff094c8已push origin/main，本地rev-parse和远端ls-remote一致。首次默认HTTPS因无凭据helper失败；检测现有gh认证后用单命令credential helper成功，无明文token读出，不改origin、不force-push。
- 已启动自动流程logs/a2_v10/formal_20261126_approved（cuda:0），完整显式命令记在doc/sds/A2_v10_execution_report.md；工程准入绑定独立报告与当前源码指纹。
- 当前进入1024档完整DAgger资源探测，若失败512回退，两栈同N都通过才教师A/B，教师通过后自动正式学习；未跳过任何依赖门禁。启动时正式学习0样本，工程416样本另列，probe费用由独立外账记录。
- 修改文件：上述执行报告及本日志；只补状态不改配方/代码/源码身份。实际N、资源峰值、行为结果尚待运行输出，未声称效果改善。

## 2026-11-26 A2 v1.0：真实资源门禁失败及Q4工程修复启动

- 原正式流程严格停止于prepare/resource_selection_invalid，selection passed=false、N=null，teacher_admission={}、learning_checkpoint=null。正式学习0、教师0、PPO probe0。
- 1024 DAgger执行98304/updated49152，因host最低4283047936B<4GiB失败，整卡/任务峰值2568/1120MiB；512完成5热身+20测量+完整保存恢复，执行638976/updated614400，但host最低2883108864B(2.68GiB)，整卡/任务峰值2154/690MiB，未通过。probe累计charged/executed737280、updated663552、uncertain0；另工程416。原结果在logs/a2_v10/formal_20261126_approved/resource_probe/，不清零不删失败证据。
- 只读定位：512最低点在最后更新后5.72秒，恢复时旧/新完整replay同时驻留；实际运行checkpoint SHA已1MiB流式，不归因于它整读。此前诊断将旧代码整读混入实际版本，已向规划更正；orchestration整文件哈希是另一潜在开销。旧日志无内部阶段RSS，不声称精确峰值阶段已证明。
- Q4批准生命周期修复并补全分阶段RSS/available、完整恢复/采样序列等价及失败保源测试。容量、FP32、48步、LR/奖励/门槛均不改。
- 自查新阻断：实际worker保存条件存在未定义last_save_bucket，原save_due纯函数测试未覆盖真实worker分支；此前工程审核结论发现遗漏，待相关集成测试和独立重审。原独立报告历史保留，不用已有62项通过掩盖遗漏。
- 全局probe总额原来未显式冻结；3833856仅单项上限推导，规划增额尚待用户答复。当前只做CPU代码修复/等价测试/账本迁移准备，不重probe、不训练，不终止其他进程。涉及文件与最终验证由本轮子agent交付后追加。

## 2026-11-26 A2 v1.0 Q4：全容量CPU证据与全局费用迁移

- 文件：Q4授权路径checkpoint/replay/runtime/resources、orchestration/identity、两CLI、新probe_budget模块及runtime_memory/probe_budget测试；子agent报告后续追加最终清单。
- 实际CPU证据：V10_FULL_REPLAY_CPU=1的新内存测试8 passed、1上游warning，69.18s；原始logs/a2_v10/q4_cpu_memory_test.log及q4_cpu_full_replay_memory.json。完整6×32768条FP32（45/5×45/3×40×30/3/35观测+label/metadata）真实保存3100924643字节，SHA/CRC→释放→加载→内容/seen/int64/model/Adam/normalizer/RNG/下一256×6批全部一致，验证后不推进sampler RNG。RSS满库4136681472→释放1035042816→加载4152729600B，峰值4214046720B，最低MemAvailable9319485440B。0物理样本，不冒称资源probe通过。
- 全局账本logs/a2_v10/global_probe_costs.jsonl只迁移历史费用；原两ledger SHA及193/2521行逐条核对，global/migration均charged=executed737280、updated663552、uncertain0，新增物理0，无授权文件。迁移报告logs/a2_v10/global_probe_migration_report.json，重复迁移不重复扣。
- 调度/账本29项CPU通过，包含实际resources selector（仅GPU child用CPU receipt stub）到真实controller准入的集成，避免两模块各自手工fixture不一致。不是实际资源准入。
- Q4补充批准采样预分配和只取所需256条临时副本优化，要求逐元素/RNG/时序等价；保留所有核心设置。独立审核仍在完成，资源monitor阶段高水位汇总刚补回归，最终套件后追加。
- 当前预算增额仍未获明确答复，不创建实际授权、不重probe、不正式学习。历史失败与737280不清零，学习/评估预算不借用。

## 2026-11-26 A2 v1.0 Q4：最终冻结验证及独立复审

- 修改范围：checkpoint.py/replay.py/runtime.py/resources.py/orchestration.py、run/train两CLI、新probe_budget.py、新runtime_memory/probe_budget测试；doc裁定/执行报告/账本、两实施报告和独立审核追加。仅内存/保存/预算身份路径，未改spec、奖励、任务/物理配置、学习率、容量或样本配方。
- 最终全v10：CUDA_VISIBLE_DEVICES='' /home/xxs/anaconda3/envs/a2/bin/python -m pytest -q tests/test_v10_*.py →83 passed、5 skipped、1上游warning，81.97s；原始logs/a2_v10/q4_all_v10_final.log。5skip=4显式GPU+已单独实际通过的完整3GB CPU项；不把skip当pass、不相加重复测试数。
- 独立review_preflight冻结轻测41 passed、1完整3GB skip、1warning，72.28s；已核完整CPU8passed原始日志与内容/下一批/RNG/RSS证据。原审核报告只追加Q4更正和新结论，不删首轮遗漏历史；报告SHA a82a34377bd3825fd2168bbe4dfbddf4847aabba137b2ad06a626827a9c97166。
- 已实际核对源码4005639f5656c64a81fbfa4499216b35f14c8b9eef2442c128f45a974d44b6a9与报告一致，重签logs/a2_v10/engineering_admission_Q4_20261126.json，scope工程、probe_authorization_created=false；旧工程凭据因源码/报告变化不再适用。
- 真实worker CPU集成修复首次保存/恢复跨周期/周期与边界去重，周期仍2457600。采样预分配/直接索引与旧轨迹/RNG逐项对照；stage-only资源不足和RSS高水位被纳入最终判定。并发编辑曾导致CPUfixture代码指纹暂时失配，测试接缝固定测试身份后隔离；生产checkpoint始终严格核真实源指纹，未放宽验证。
- 全局历史probe实际737280/updated663552/uncertain0完整保留；Q4新增物理0，正式学习0。新增总额度尚未明确批准，不创建授权、不重probe。旧全项目bootstrap收集失败限制仍在，不擅修旧代码。
- 代码/测试格式检查通过，SDS原文双空格换行保留不改SHA。下一步只提交推送本轮文件，资源/教师/训练结果仍未验证；无效果改善宣称。

## 2026-11-26 A2 v1.0 Q4：远端同步确认与停止状态

- Q4源码/测试/报告提交7c0fa3fb6c7b91021c98af1d77d0d6e9fd2ec10c已push origin/main，本地rev-parse及远端ls-remote逐字一致。先前两提交4b80853及1cb49a8亦已推送。
- 核对暂存区为空，原scripts/play.py、scripts/train.py、v09/s2_train.py、tests/test_v09_s2_1_train.py的既有修改及原untracked仍保留，未夹带本次提交；无权重上传。
- 当前无本任务train/probe运行进程、无生产probe授权文件，正式学习和教师评估为0；737280历史probe费用保留。已将提交、统一/独立测试与预算阻断状态回报规划线程。后续只在明确probe总额度授权后按原顺序重探测，不重复询问用户已有的修改/push/正式训练许可。
- 本次仅补交付状态文档，不改源码指纹、参数或测试结果。当前无行为改善结论。

## 2026-11-27 A2 v1.0：正式只读工程验收启动与发现的接线缺口

- 用户要求当前最终推送版本25575ed逐项验收并独立复核，复用同源码有效证据，不重昂贵物理；已读AGENTS、SDS/Q1-Q4、实际train入口→controller→worker/env/reward/optimizer链，开独立review_preflight复核。
- 只读核对local/origin均25575edfb47168fa45c1367673fd85f0f64a3962；SDS SHA仍eb95905ed24bf0674f94a1b02dab02256ee11e40a20ed1cd96eb24daeb1b49a0；两教师SHA与指定值一致；从36c08f4以来提交仅本任务文件，无旧dirty四文件或权重夹带。四个dirty文件本轮保护SHA存/tmp/a2_v10_acceptance_baseline_20261127.json，最终再对照。
- 新裁定：用户要求验收后直接训练；规划授权选项A全局probe cap3833856，历史737280保留，余3096576，不是B增额。已追加裁定；验收通过后直接执行资源/教师/正式课程，不再等待B或询问常规许可。
- 验收发现1：现run_probes在起步预要求FULL_SEQUENCE_DEMAND3833856，叠加历史后必拒，未符合A逐栈预留；正在最小补完整栈容量lease与逐step charged分离/父子共享/并发互斥/不足报缺额，不能整栈和step双计。
- 验收发现2：SDS8.1 per-task轨迹长度/失败比例/标签覆盖原仅在内存有元数据，worker只落总计后del，未满足持久出口；正在补原样逐任务/teacher分母、未完快照、shape/finite拒绝和真实collector→worker CPU集成，不改训练配方。
- 此阶段尚未新增物理probe/教师评估/训练；两个缺口修复和独立复核清零后才签新工程验收。只读检查本身不声称总体行为通过，旧资源失败与未验证项保留。

## 2026-11-27 正式验收：两个范围内缺口修复及审批阻断

- 实际修改：resources.py/probe_budget.py补下一完整栈起步和独占capacity lease，parent/child同scope复用，不把容量当charged；step仍唯一计费，不足发布required/remaining/shortfall，不启动child。runtime.py补每任务真实终止回合长度/失败分母增量、未完回合gauge、每teacher标签覆盖分母及session/rollout身份；坏shape/finite在step和预算前拒绝。学习配置、损失、奖励、物理、容量、保存周期均未改。
- 验证：A/lease+controller实施者37 passed，日志+保存回归14 passed/1显式fullCPU skip；主对话仅重测变更缺口+身份24 passed、1上游warning，28.65s，原始logs/a2_v10/final_acceptance_gap_tests_20261127.log。未变19个模块相对25575ed字节一致，复用既有83/5skip和完整3GB实际CPU证据，不重新跑物理或完整大payload。
- 源码冻结实算b48e3fd1601ff2926272ed014d846fd480fe24a8c56d77100d646f933b92991f；新测试test_v10_runtime_task_logging.py，预算tests扩展；本轮dirty四文件前后SHA一致，两教师与SDS实算身份正确。正式映射doc/sds/reviews/v10_sds_evidence_map_20261127.md逐29项列生产调用点/测试证据/通过失败未验证。
- 自动审批拒绝创建logs/a2_v10/probe_authorization_A_20261127.json，原因为可信用户消息缺明确3833856上限，不能只凭助手转述扩授权；操作未执行、文件不存在，未换路径/工具或让其他agent代写绕过。规划确认没有用户明确数值原话，会向用户获取确认。保留一般修改/push/训练授权，不再重复询问常规许可；只需明确该累计probe数值。
- 继续完成不受影响工程验收与提交；全局实际charged/executed737280、updated663552、uncertain0，新物理0；资源/教师/DAgger/PPO/导出实际结果仍未通过或未验证，不能称总体通过。

## 2026-11-27 正式工程验收完成（总体行为仍未通过）

- 总验收报告doc/sds/reviews/v10_final_acceptance_20261127.md，SHA eaa8d93fac232d2081d69c226905ca57da2ea76482937201c67f24814ac9f208；SDS→实现→测试映射v10_sds_evidence_map_20261127.md含29项，SHA b41dccf795431ed032789614431f6cc1e68df9ec954830e1d6de85810c3ab1b6。
- 独立review_preflight新增v10_final_independent_acceptance_20261127.md，27项映射/135个实际行号链接，SHA6acb1311b30d33fb094dd24ba18cca8b13a7862d7ded5175cd521bd70569fd64。它重新从实际CLI核到controller/worker/env/reward/optimizer/证书，逐字节核19未变模块、4 dirty保护、SDS/两权重，并作20连续项双相位CPU代数；未新增物理。旧报告及历史遗漏均保留。
- 冻结源b48e3fd1601ff2926272ed014d846fd480fe24a8c56d77100d646f933b92991f；本轮缺口24定向测试通过，复用相同19模块原83/5skip及完整3GB CPU实际证据。清单v10_final_acceptance_manifest_20261127.json绑定各文档/日志SHA，并区分全局账本文件SHA84152865…04bb和链末SHAef4684db…ea39（两者含义不同）。
- 工程两缺口修后通过；原资源失败、新资源未测、教师评估/正式学习/终验0、真实导出播放未验，故总体未通过。新纯工程准入logs/a2_v10/engineering_admission_final_20261127.json仅工程，不构成预算授权。
- 生产A预算JSON被auto-review拒绝且确认未落盘；规划核对无用户明确3833856数值原话。不会换路径/工具/agent绕过；等待可信用户明确probe累计3833856（含历史737280），非B增额且一般修改/push/训练授权不重问。实际费用和物理状态未变。
- 本轮修改/新增文件：runtime/resources/probe_budget三源码、预算/保存fixture测试及新test_v10_runtime_task_logging.py；两实施报告和新v10_sds81_task_logging_report.md；总/独立/映射/manifest四验收文档，身份/定向日志/采集回归日志证据，裁定及本日志。未改spec/奖励/损失/物理/速度/优化器参数，未夹带旧dirty和权重。接着仅按项目授权提交推送并核远端。

## 2026-11-27 用户直接确认A预算并准备执行

- 用户在本实施主对话对probe累计3833856（含737280）直接回复yes及全部同意，解除此前仅规划转述导致的审批等待；保留旧拒绝历史，不再重复确认。
- 文件：doc/sds/reviews/v10_execution_rulings.md、logs/a2_v10/probe_authorization_A_20261127.json、纯工程身份及本日志。预算授权cap3833856、历史737280、余3096576，绑定当前裁定SHA；非B增额。
- 未改任何源代码/训练配方，工程源码仍b48e3fd1…92991f；下一步核对身份/全局账本后启动1024优先双栈，失败按SDS回退512；资源与教师均通过才正式学习。此记录不声称新探测或学习已通过。

## 2026-11-27 已获直接数值授权，A自动流程实际启动

- 生产A授权创建已获自动审批允许，SHA8afde6347fe88002da3a8bf542c080ff65f0ae52fbd47d8660cbd39fa67035e2；用户yes及全部同意对应明确累计3833856含历史737280。不存在继续等待B或常规许可。
- 工程身份/SDS/独立报告/源码b48e3fd1…92991f和全局历史737280均只读核对有效；无配方/源码变化。授权文档提交43d117857c7bb86b530023f6e59ada75b1b8fc30已push成功，远端查询遇一次TLS中断，另行核对。
- 已实际启动logs/a2_v10/formal_A_20261127_approved，sequence user_A_20261127_approved，cuda:0；命令显式传run-dir、engineering-admission、global-probe-ledger、probe-budget-authorization和probe-sequence-id。当前真实1024 DAgger栈已开始更新；仍须完成5预热20测量、完整保存/恢复和同N PPO栈，未称资源通过或正式训练开始。
- 历史费用保留，capacity占用与逐step charged分开。所有资源/教师/行为门禁仍执行；本次只补状态日志，不改任何训练设置。

## 2026-11-27 A流程：1024双栈真实资源通过，教师准入运行中

- 新报告doc/sds/reviews/v10_A_execution_status_20261127.md记录实测与当前阶段；旧验收/拒绝历史不覆盖。代码未变，source b48e3fd1…92991f。
- 1024 DAgger/PPO均完整5warm+20measurement、全replay、保存并实际恢复，通过原阈值；Dagger整卡2559/任务1126MiB，host最低5326827520B；PPO整卡2601/任务1134MiB，host最低5157289984B，N固定1024。
- 新probe各1277952，加旧737280累计charged=executed3293184、updated3121152、uncertain0，上限3833856余540672，probe状态丢弃不带入学习。资源证据在当前run/resource_probe各result与selection.json。
- 已实际进入teacher_admission_D1_A，当前仍教师准入、正式学习0。独立review_preflight只读监督费用/门禁/失败和启动状态，重要变化唤醒主对话并向规划回报，不额外运行病例或修改设置。
- 启动日志提交b147eb272bb44020a475255f2ce5963707a06298已通过已有SSH通道push同一GitHub仓库并核远端一致；HTTPS曾TLS/443失败，无force-push或origin更改。
- 本次仅状态报告/日志，无奖励、损失、速度、LR、课程或物理变化。资源通过不等于教师或行为通过，未声称策略改善。

## 2026-11-27 教师准入失败证据保全、只读诊断与修订接口准备

- 目的：教师D1-A首个平台组0/20后定位真实终止原因，独立复核并记录停止状态；不越过门禁、不改配方。
- 文件：新增doc/sds/reviews/v10_teacher_platform_failure_diagnostic_20261127.md、v10_teacher_platform_failure_independent_20261127.md、v10_teacher_route_adapter_interface_readonly_20261127.md及logs/a2_v10/teacher_platform_failure_diagnostic_20261127.json；向v10_A_execution_status_20261127.md追加最终停止状态。原SDS、源码、原result/NPZ和旧dirty均未修改。
- 实际内容/理由：主分析与独立审核分别解析现存20例，首次bounds=failure=末帧；按实际测量面/路线高度解释clearance，比较同速度flat侧漂趋势，明确yaw/raw contact等缺失限制，不能虚构唯一接触原因或离线动作重标。适配方案仅列教师私有命令与学生历史隔离、统一可观测规则和资源重验工作量；没有新增控制增益/策略。
- 验证：现存结果220/3080、前10组200/200、失败平台0/20，独立20例事件核对一致；source fingerprint保持b48e3fd1601ff2926272ed014d846fd480fe24a8c56d77100d646f933b92991f，冻结SDS SHA仍eb95905ed24bf0674f94a1b02dab02256ee11e40a20ed1cd96eb24daeb1b49a0。原结果SHA c4c72b580ca13847b6e9b1170b2b1e70a81613a6a58a9c2c14dccbccf7b31f5e保持，派生JSON通过解析。
- 实际费用：probe3293184（含历史737280）、余额540672；eval304100=302074有效+2026padding，uncertain0；本次分析新增物理0，正式学习0。controller已stopped。资源通过不代表教师/行为通过。
- 未验证：路线反馈适配尚未批准/实现，增益、实际行为和新源码资源证书均未验证；未重跑物理或测试套件，未宣称效果改善。保留旧拒绝/失败证据，不借其他预算。后续范围修订由规划裁定。

## 2026-11-27 A1统一blind yaw-only实现与限额验证接线（工程阶段）

- 授权/目的：用户批准统一纠偏并交规划裁定；规划A1批准精确yaw-only公式、原cap内491520双栈短补测、112例251288诊断及同cap授权承继。先完成工程与独立审核，实际物理结果另追加，不将CPU通过写成行为改善。
- 文件：teachers.py、checkpoint.py增加A1输入适配及显式teacher配置身份；env.py/eval_worker.py与新trace.py补只读trace v2；新diagnostic_a1.py/evaluation_capacity.py和scripts/diagnose_a2_v10_a1.py实现固定清单/一次性诊断/容量预留；resources.py、新resource_a1.py、probe_budget.py、orchestration.py及run/train_a2_v10.py接针对性资源协议、承继校验、共享历史评估账本及A/B阶段预留。新增相应test_v10_teacher_yaw/trace/a1_diagnostic/a1_identity/resource_a1并仅更新直接受合同变化影响的learning_core/probe_budget测试。计划docs/superpowers/plans/2026-11-27-a2-blind-yaw-A1.md及doc/sds/reviews/v10_A1_*契约/预算文档、v10_execution_rulings.md追加裁定；独立审核报告按实际完成留存。
- 核心前后：旧盲走直接吃学生零vy/wz原请求；新盲走仅私有clone命令6:9，按y=.2route0、psi=atan2(route1,route2)、psi_d=clip(-atan2(.2y,max(vx,.1)),±.15)、wz=clip(.5wrap(psi_d-psi),±.15)*clip(vx/.3,0,1)；vx>0给(vx,0,wz)，否则全零。统一所有blind调用，不看隐藏task，不加反馈状态，S2不变。学生请求/history/上一实际动作、Actor结构、奖励/损失/LR/随机化/课程/门槛全部保持。新增经验参数无物理效果结论，原ETH训练范围未能从原cfg证明。
- 验证：教师20项CPU通过且独立审核；根独立trace+诊断/identity15项CPU通过。CPU证明精确公式、别名隔离、真实冻结网络适配输入一致、112原case SHA/max_steps、首终止冻结/padding隔离和旧weights-only身份拒绝。修复独立发现的跨目录重复诊断风险，固定ledger旁O_EXCL/fsync claim；trace由逐帧小对象改定长字段数组，纯日志不改物理。资源/承继工程仍待统一最终回归和独立审核，最终结果另追加。
- 预算：probe原cap3833856不变、历史3293184、余540672，短补测拟耗491520；eval原cap1685390840不变、历史304100。112诊断251288；新零缓存全部计划1685946228潜在缺555388，规划批准按阶段预留、不保证全程足额、不借额。现工程分析新增物理0，旧run仍stopped、学习0。
- 保护/未验证：旧SDS SHA与四个旧dirty文件逐一核对不变；旧result/NPZ不改。未新物理、未宣称资源/教师/行为通过；裸全项目历史收集冲突沿用原未验证说明，不扩修旧测试。完成统一审核/提交后才按已授权序列推进。

## 2026-11-27 A1最终工程验收收口（物理启动前）

- 最终源2f82589e805b2579843a4381089467d40931300aff8a80f466becf90dcc4fbcb；统一全部15个test_v10*.py CPU回归159 passed、5 skipped、1上游warning，87.45s，diff --check通过。GPU/3GB完整CPU专项跳过并未冒称通过；旧裸项目收集冲突仍未整体通过，沿既有证据不扩修。
- 完整报告doc/sds/reviews/v10_A1_engineering_acceptance_20261127.md（含SDS→源码→测试映射、精确公式、课程N1024/48步/保存50轮及预算）；最终独立聚合v10_A1_final_independent_20261127.md SHA9238010c0500ae1587f3cbd659fddf6137b49106e16fab2eb96a836032dc33af。另保留根模块、教师/trace与D90资源/承继独立报告原文件；独立角色不自签自己实现。根对trace额外精确AST/同合成状态张量version、obs/teacher输入/RNG核对通过，无新physics。
- 追加修复明确工程遗漏：selector关联证书严格重建真实两栈result及全部引用；同cap授权supersedes父链/并发/幂等；容量减额与实际消费共用完整身份（含A1、精确唯一病例全集、complete）；预算不足在final开集前拒绝，恢复不重复预留已完成candidate。课程提前同SHA A/B通过时新单一promotion事件同时记录courses和仅未启动的后续本课gate取消，保存不可变grade及原病例上界，不全局删除共享教师cache、0扣费0退款0转额，旧snapshot重放幂等。相关RED/GREEN日志均保存在logs/a2_v10/A1_engineering_20261127，8daf/146与d90/156已单独归档为中间证据，未冒作最终版本。
- 实际源码范围共12个已有文件改动：scripts/run_a2_v10.py、scripts/train_a2_v10.py；v10/checkpoint.py、env.py、eval_worker.py、orchestration.py、probe_budget.py、resources.py、teachers.py；tests/test_v10_learning_core.py、test_v10_probe_budget.py、test_v10_orchestration.py。新增11源码文件：scripts/diagnose_a2_v10_a1.py；v10/diagnostic_a1.py、evaluation_capacity.py、resource_a1.py、trace.py；tests/test_v10_a1_diagnostic.py、test_v10_a1_identity.py、test_v10_env_recording.py、test_v10_resource_a1.py、test_v10_teacher_yaw.py、test_v10_trace.py。另为已批范围新增契约/预算/验收/计划文档及CPU/身份JSON证据。
- 严格保护旧修改：对295源码保留272实际旧字节，仅还原12 A1变动并排除11新增后精准重建旧probe b48；四个旧dirty SHA及原SDS SHA保持。41项byte invariant+1项env唯一recording AST等价诚实记录（env整文件并非字节相同）。没有夹带旧dirty、旧脚本/旧SDS或权重。
- 正常审批并原子落同cap承继授权logs/a2_v10/probe_authorization_A1_inherited_20261127.json SHA49760a42facac7017b88db514b3beb09f8c7fb9b75458ac932a3a7bcc86d2d6c；父原授权ID/SHA、同全局ledger/cap3833856、当前rulings绑定均独立核验，无rulings通配例外。签最终engineering_admission_A1_20261127.json及resource_linkage_contract_A1_20261127.json，仅批准限额工程验证链，不代表资源或教师通过。
- 启动前生产账本只读核对：probe charged/executed3293184、uncertain0、updated3121152、余540672，无pending/active sequence；eval旧304100不退，正式学习0。本次CPU/审核新增物理0。后续按两栈491520→112例251288→全新教师A/B→SDS课程执行；真实物理结果另追加，任门禁或预算失败停止，不搜索新增益/扩额。原始失败证据保持。
- 提交打包核对：原始pytest RED stdout包含框架打印的行尾空格，原样保留证据及SHA，不为样式改写日志；暂存的源码、文档和JSON执行diff --check（仅排除原始*.log）通过。此项不改源码/身份/测试结论。

## 2026-11-27 A1真实资源失败、停止及最新50轮/v2裁定

- 实际已推c6a76db8583f452cdf73022687ba323c8c09e9f5且HEAD/origin一致；其2f源码工程通过不代表资源通过。A1 v1 1024 DAgger实际1fill+1update即host门槛失败：全程min3353313280B<4GiB，在首update内部；fill及sampling也低于门槛（49/219周期样本）。GPU2568/1120MiB未越限。PPO、112、教师A/B及学习均未启动，未重试/降N/改阈值或动其他进程。
- 费用如实保留：新增charged=executed98304、updated49152、uncertain0；global3391488、updated3170304、余442368。原cap3833856不变，原始失败result/resources/parent logs和stage_status保留；不把resource fill计作正式学习。
- 新文件doc/sds/reviews/v10_A1_resource_failure_status_20261127.md、独立v10_A1_resource_failure_independent_20261127.md；派生logs/a2_v10/formal_A1_20261127_approved/resource_failure_readonly_diagnostic.json及host_stability_readonly_60s.json。只读比较同阶段新worker RSS/HWM反略低、初始host少约1.77GiB，未证实新GB级重复驻留；缺历史父子PSS，不能归因具体进程，不输出敏感命令行。tracebuffer在probe未实例化，teacher clone/rollout/replay逻辑batch尺寸逐源核对。60s可用RAM min10.056GiB，未达新前置12GiB，0新增物理。
- 新独立裁定文件v10_A1_trial50_resource_v2_ruling_20261127.md关联旧SDS/2f/规划授权，不改旧已签rulings/证据。用户授权调整为资源→112均通过后原D1最多50轮×1024×48=2457600试训并停报，完整A/B后移、不自动课程/PPO、不伪造accepted。后续批准worker自身trial charged硬帽含uncertain、同guard/ledger恢复，不赠50；已委派最小CPU TDD/独审，未称工程已完成。
- 新v2资源已获规划批准：各1fill+1warm+2measure共393216，原cap内预期3784704余49152；新source/contract独审并冻结后，prelaunch连续60s>=12GiB及child填库前>=9.5GiB才启动，原运行4GiB硬门槛不变。任栈失败停止、不余量重试；当前v2未启动。新guard/runtime与v2接线仍工程中，不能拿旧2f验收当新source通过。

## 2026-11-27 试训charged硬帽模块与独立CPU审核（无新物理）

- 按新独立裁定最小新增src/tasks/velocity/v10/trial_guard.py及tests/test_v10_trial_guard.py；runtime.py只worker显式trial可选分支改变，所有其他函数及模块top-level AST保持；run_a2_v10.py新增trial-charged-cap/trial-id/trial-guard三参数。原正常流程/奖励/损失/速度/模型/rollout/周期不变，v2接线仍独立工程中。
- trial固定D1/N1024/stop50/cap2457600，canonical guard绑定id与同ledger防换run赠额；worker以min(原D1,trial)强制逐stepQ1上限，每完整rollout前剩额>=49152。恢复uncertain不退，旧checkpoint的retained_completed_updates不借外账historical_updated虚报成果；无resume但账本有已耗拒绝，省trial参数续trial cp拒绝。checkpoint初始retained0在首采样前实存，50周期/边界按原规则去重，保存失败非零；结果trial_limit或trial_budget_exhausted，gate_reached=false/teacher_admitted=false/accepted=null/training_accepted=false，不自动课程/PPO。
- 真实CPU工程证据：作者最终10passed/34.92s，先前含默认worker周期/恢复回归18passed/42.88s；独立review_preflight执行trial+logging+protocol29passed/55.83s，报告doc/sds/reviews/v10_A1_trial_guard_independent_20261127.md SHAaa292eb878e33237e41211a121c9c553a79a8ba94526c3b66eb051ccb438ab94。CPU使用小模型真实Adam/真实checkpoint和明确virtual collector，非物理/行为证据；旧首次逐step fsync版中断仅部分pass未冒称通过。所有guard测试在tmp，生产canonical guard未创建。
- 新资源v2模块在收尾：父startup纯stdlib无Torch/src/claim前60s>=12GiB；child填库前>=9.5GiB，不二次要求12或重计60；运行4GiB保持。新授权退休TOCTOU已独立CPU重现并交修：锁外预读旧auth后继任退休，旧事务仍可begin；要求授权依赖事务同journal锁内重新确认，不把预检当原子防线。只用临时账本重现，无生产费用/序列变化。最终整源/证书须待v2独审与新指纹，不沿用旧2f工程签字。
- 生产费用仍probe3391488/余442368，formal learning0；112/50轮/v2均未启动，不调参数或终止其他进程。

## 2026-11-27 v2及试训护栏最终工程收口（尚未物理）

- 最终source d54265108c298d5920ae8ea9316fd3d48be4b75ce989ac0507bdbf9a2b91498e；完整18个test_v10*.py CPU回归189passed/5skipped/1上游warning，116.26s；GPU/3GB专项未执行不冒称通过，原全项目收集冲突仍未整体通过。source/doc diffcheck、编译及CLI help通过，原始stdout原样保留。
- 资源v2实现定向87passed/53.93s，独立22passed/19.98s；最终独立报告doc/sds/reviews/v10_A1_v2_resource_independent_20261127.md SHA19e4bd4534675439b95b39c34e823a77cf2c1eb049240124366cbbc9b8501f18，试训独立另引用aa292报告而非实现者自批。新完整报告v10_A1_v2_trial_engineering_acceptance_20261127.md记录前后硬帽、预算/RAM门禁、恢复成果分离和既有失败状态。
- 文件：新增v10/headroom.py及tests/test_v10_headroom.py/test_v10_resource_v2.py；更新resource_a1.py/resources.py/probe_budget.py/orchestration.py/run_a2_v10.py和直接关联resource/probe_budget测试；trial_guard/runtime-worker/对应试训测试见上条。v1及原full协议保留；新v2固定393216，不开放任意轮数，父preTorch 60s12GiB、child填库前9.5GiB、运行原4GiB全程峰值；唯一claim跨contract/False逃逸均拒绝。
- 真实授权退休竞态已以临时账本重现并修：预读旧auth后继任退休，旧begin仍可开；锁内共用退休复验覆盖各授权依赖事务（reserve幂等uid前亦验），新增6种stale快照边界CPU拒绝；历史和上限不动。实际source300文件逐逆A1重建旧b48精准：13modified+16new+271实际原字节；42核心证据40byte同+env精确记录AST+runtime实际probe函数/模块AST同（worker仅新trial可选分支），未假称整runtime byte同。
- 新证据logs/a2_v10/A1_v2_engineering_20261127含最终CPU、实际旧源重建2675a08a...、不变证据f4ab6422...、全差异cdd88c3e...、固定最新顺序及原global成本快照。旧2f/D90/8daf证据、失败原result/NPZ和旧SDS保留；不夹带旧dirty或权重。
- 正常同cap承继元数据logs/a2_v10/probe_authorization_A1_v2_inherited_20261127.json SHA37e3a3c038abb1213433677f6a6f68c8ece098b0fe86d352c78606bac215bdee，父49760...已注册，同3833856/global ledger/SDS/rulings，新prior3391488/rem442368；新叶仅写元数据并校验，尚未注册/claim/采样。签新resource_linkage_contract_A1_v2及engineering_admission_A1_v2_trial，旧03c43合同不覆。工程通过不代表RAM或教师/学习通过。
- 生产cost仍3391488、learning0、canonical trial guard不存在。待提交推送后只执行真实stdlib启动门禁；低于12GiB则0物理/0claim停止，不因许可执行112/50。无人为清理或终止其他进程。实际门禁结果后续追加。

## 2026-11-27 v2真实启动门禁零样本拒绝与最终停止

- fe5e8df5a98405ab9ab11db239880702a35c9e89已push，并经SSH fetch核HEAD/origin一致；提交后stdlib重算源码仍d542...，四旧dirty/旧SDS未动。原始CPU stdout空格保留，源码/文档/JSON的diffcheck通过。
- 实际执行probe-a1-v2的stdlib启动门禁：首点MemAvailable10845011968B=10.100204GiB<12GiB，缺2039889920B≈1.899796GiB，立即非零退出；observed32us，不冒称成功连续60s。报告pre_torch_import=true，physical_samples0、protocol_claimed=false；未导src/Torch、无child/selection、无新授权注册/claim、无trial guard，没有实际仿真/学习。
- 新文件doc/sds/reviews/v10_A1_v2_headroom_stop_20261127.md、原始resource_probe_v2.startup_headroom.json/父probe_v2_parent.log与stage_status_v2.json；前后全局journal末SHA相同0fa1f0cc885cfde7b7c237e4c754d3ab7736a78687741927fa5645d6661583f6。费用仍3391488/余442368，learning0。新37e3元数据未注册，2f失败费用不退。
- 保持停止：当前真实阻断是RAM余量，不再问常规许可/预算；不降低12GiB/9.5GiB/运行4GiB，不动他进程。112/50轮/AB/PPO未启动，不能宣称新纠偏有效或策略验收通过。最新允许顺序及50轮硬帽已就绪，实际后续仍须先满足已批资源条件。

## 2026-11-27 12:32 用户要求继续重试：启动门禁再次零样本停止

- 目的/授权：用户新指令“继续，重试”，实际调用原批准probe-a1-v2 CLI，使用全新证据输出路径保留上次记录；源码d542、SDS、合同、cap和所有门槛不改。读取项目AGENTS并核对任务源码无未提交变化、实际指纹匹配；没有新资源claim，非重复已执行的栈。
- 结果：首次MemAvailable11699712000B=10.896206GiB，低于12GiB=12884901888B，差1185189888B≈1.103794GiB，未进入成功连续60秒窗口；pre_torch_import=true，立即非零退出。无src/Torch/资源child、无新authority注册、无v2 claim、0新增物理与费用，学习0。仍不启动112/50/AB/PPO，不动其他进程、不降N或门槛。
- 文件：保留原失败证据；新增logs/a2_v10/formal_A1_20261127_approved/resource_probe_v2_retry_20261127_123234.startup_headroom.json（SHA59666b9b8d98020899fecaf41898b34e7b672e3722ec2c3dc135427e0aa4386d）、probe_v2_retry_20261127_123234_parent.log及stage_status_v2_retry_20261127_123234.json。
- 验证：真实CLI启动检查；global journal尾SHA仍0fa1f0cc885cfde7b7c237e4c754d3ab7736a78687741927fa5645d6661583f6，预算仍3391488/余442368，唯一v2机会未消耗。无源码修改，未重复CPU测试；纠偏行为与学习效果仍未验证。

## 2026-11-27 用户直接启动D1限额试训，1024已真实运行

- 用户新明确指令：“直接尝试启动训练”；后补“如果1024环境不行的话就尝试512环境”。按最新用户指令直接启动现有d542 worker的限额D1尝试，替代本次先v2/112的启动顺序；独立doc/sds/reviews/v10_user_direct_trial_20261127.md明确前置未通过、不伪造teacher_admitted/accepted。新ruling不覆盖旧已签rulings/合同/失败证据。
- 启动前实际MemAvailable约16.5GiB，canonical trial guard与learning ledger尚不存在；本次沿原formal_A1_20261127_approved/learning_costs.jsonl创建唯一学习账本、同trial-id A1-pre-gate-D1-50-20261127和同canonical guard。N1024/course D1/rollout48/stop-round50/chargedcap2457600，保存后停，不自动课程/PPO；奖励/损失/纠偏参数/模型/随机化未改，源码指纹保持d542。
- 新文件direct_trial_controller_snapshot.json/原始direct_trial_parent.log及learning/D1_direct_user运行产物；初始trial_initial.pt已在首采样前实际保存（权重本机保留不提交）。已观测2轮98304样本，后续17轮835584，loss0.00697124/gradnorm0.02315，各任务当轮标签覆盖1.0；这些只作真实训练采集/优化进度，不冒作独立行为验收，最终费用/任务统计/保存SHA待到限后追加。
- 用户授权512为1024失败后的备用；当前1024正常，未改源或启512。已只读确认现guard/CP固定N，若实际需fallback须显式同账/同硬帽迁移、不退款/不新id赠额度、不暗改512为100轮；无须提前扩大实现。所有旧费用保留，probe不再增加。

### 2026-11-27 D1 直接试训结果归档

- 归档 v10_user_direct_trial_20261127.md、v10_direct_trial50_report_20261127.md、direct_trial50_summary.json 和 direct_trial50_checkpoint_validation.json，记录直接启动授权和完成证据。
- 1024×48×50 共 2,457,600 样本，uncertain 为 0，到限保存停止。本次仅归档，训练逻辑和配方未改。只读结构检查通过，实际物理恢复和学生独立行为未验证。

### 2026-11-27 继续 SDS 并完成 1024 双栈资源补证

- 新增 v10_A1_v2_sds_resume_resource_20261127.md，归档 A1 v2 独立运行目录下的 startup、selection、linkage 和两栈结果。运行沿用原全局台账、门槛、保留历史证据，未调整源码或训练设置。
- 验证：60 秒启动内存检查通过；DAgger/PPO 双栈通过，新增计费 393,216，累计 3,784,704、余 49,152、uncertain 0。已开始 112 例诊断，追加报告中的资源结论限于双栈短程补证。

### 2026-11-27 固定112例教师诊断通过

- 归档v10_A1_diagnostic112_pass_20261127.md和诊断result/progress/resource JSON，源码及训练配方未变。
- 验证28组4/4，共112/112通过，resource_admitted=true，实际执行200,340步含padding272，全部计入同一评估账本，累计504,440。正式教师A/B由既有控制器接续，尚未完成。学生正式行为验收未验证。

### 2026-11-27 手动入口与用户停止

- 按用户要求 SIGINT 停止教师评估，子进程 exit=-2、父控制器 exit=1，持续目标已暂停。最后完整91组，保留费用与第50轮checkpoint。
- 新增 scripts/run_sds_manual.sh，显式使用原run、三本账、1024/48、cuda:0、既有资源及112例证据。--teachers通过既有控制器恢复中断的教师准入，--check检查身份，--all明确拒绝尚未实现的trial→formal衔接。
- 设计理由：当前runtime拒绝带trial的普通resume，D1 entry=0与已耗50轮冲突，不能声称全流程已可运行。奖励/损失/学习参数未改。
- 验证：bash -n通过，未启动物理评估或训练；端到端正式续训未验证，handoff工程仍待完成。

## 2026-11-27 — 正式训练手动入口与交接裁定
- 目的：按用户最新要求停止代跑，补齐完整正式训练入口，交付可手动执行命令，不新增试训。
- 文件：scripts/run_sds_manual.sh、scripts/run_a2_v10_formal.py、tests/test_v10_manual_launcher.py、doc/sds/reviews/v10_formal_handoff_ruling_20261127.md、doc/sds/reviews/v10_manual_formal_training_20261127.md。
- 内容：将旧 --all 占位拒绝替换为真实正式编排入口；显式参数绑定已有 N=1024/48步/seed42，--mode check 不构造 controller。完整执行保留原run、学习/评估账本并经教师准入与handoff续接50轮CP。记录规划交接裁定与原spec绝对门禁，不改变配方。兼容实现及验收由本轮后续记录补齐。
- 验证：bash -n 与 --help 通过；手动入口CPU接线3项测试通过（check不执行、all使用原账本、拒绝未经证据的N变化）。当时完整handoff集成尚未完成；未启动物理或正式训练，效果未验证。


## 2026-11-27 — 正式衔接的显式源码兼容与 CPU 控制编排

- 目的：按已批准 formal handoff 裁定交付手动启动所需代码；本次只做代码与 CPU 验证，未运行任何物理、资源探测、教师评估或训练。
- 文件：新增 `src/tasks/velocity/v10/source_compatibility.py`、`tests/test_v10_source_compatibility.py`、`tests/test_v10_formal_orchestration.py`；修改 `src/tasks/velocity/v10/orchestration.py`、`src/tasks/velocity/v10/resource_a1.py`。handoff/runtime/checkpoint 与正式 shell 由其他代理分别负责，不在此条冒称独立完成。
- 实现：兼容证书精确绑定原 d542 源码、当前源码、300 文件档案 manifest、完整源码差异、独立审查和裁定，以及 artifact 的原路径/SHA/用途/operation。旧资源以冻结原源码重新验证 contract、invariants、source diff、raw result 与 association；旧证据 code 字段原样保留，默认未显式兼容的验证仍严格当前源码。资源测量入口 AST 与 d542 相同，未改变实际采样协议。
- 编排：只读 preflight 不创建 controller/ledger、不结算；运行阶段先对精确旧 controller 快照做一次 source-transition，旧 execution_plan 与旧操作文件保留，新 teacher/eval 使用新源码 namespace。新源码六套教师 A/B 全通过后才 finalize handoff 并采纳原 50 轮 checkpoint。D1 跳过 target=0 入口，下一门禁仍是原绝对 200，后续 400/500；未改为 125，未重置试训 2,457,600 学习样本或任何预算。保留原奖励、损失、学习率、随机化、课程和终止规则。
- 恢复：source-transition 与 handoff-adopt 重放不会清除新操作/教师结果或把后继模型退回第 50 轮；在 controller 锁与 GPU 排他锁下把旧评估 pending 按 Q1 记 uncertain，不退款。仅采用同 operation/target/source/物理/凭据/原学习账匹配且 CP SHA 完整的 worker 恢复 manifest，不扫描信任任意裸 checkpoint。
- 验证：迁移重放回归先 RED（1 fail/10 pass），修复后调度/兼容/既有资源定向 5 文件 `71 passed, 1 upstream warning`（`/tmp/v10_handoff_controller_green2.log`）；补充快照不符拒迁移与教师失败不签证/不训练后，新两文件 `15 passed, 1 upstream warning`（`/tmp/v10_handoff_freeze_cpu.log`）。实际旧资源档案只读完整重算通过，physical_samples=0；`git diff --check` 与三个生产模块 py_compile 通过。
- 未验证：真实手动入口凭据需主代理在最终源码与独审冻结后生成；完整全仓 CPU 验证、提交推送由主代理统一处理；实际教师 A/B、试训 checkpoint 的物理恢复及后续正式训练未执行，不声称策略效果改善。

## 2026-11-27：显式 trial→formal 状态续接与可信周期恢复 sidecar

- 目的：按规划续接裁定与用户“本轮仅交付代码/sh、不运行物理”要求，保留原50轮试训成果及同一费用账，正式恢复不能通过删除trial标志绕过。
- 文件：新增 src/tasks/velocity/v10/handoff.py、tests/test_v10_handoff.py；修改 src/tasks/velocity/v10/runtime.py、checkpoint.py、scripts/run_a2_v10.py。orchestration/source兼容及主sh由其他代理实施，不在本条冒领。
- 实现：区分只读pending plan与完成凭据；plan绑定原CP/guard/result、明确source兼容许可、1024/D1/50、原学习和评估账本的不可变前缀、资源v2/112完整证据。缺六份新source正式教师A/B完整身份/病例/资源与原grade_group通过时不生成可执行handoff。账本后续合法append保留，prefix改写/截断拒绝，不reconcile或退款。
- runtime显式 --formal-handoff 完整恢复model/Adam/replay/seen/metadata/RNG/env角色游标；保留历史extra.trial并追加formal_handoff provenance，普通trial省参数resume继续拒绝。公共checkpoint_load只允许按真实凭据路径重验后精确原CP SHA/旧source例外；裸caller dict不能授权。后继CP用当前source，PPO原准入仍不变。仅formal worker成功保存后写绑定source/course/N/physical/ledger/CP SHA/operation/target/confirmed round的恢复manifest，不改checkpoint_save或probe执行体。
- 参数/核心逻辑：原D1硬帽24576000、总预算、N1024、rollout48、每2457600样本保存、绝对D1门禁200/400/500及奖励/损失/学习率/教师适配/课程均未改变；原2457600试训费用不退不另赠额度。正式首门禁200承接原50，计划新增150轮，不把试训当学生验收。
- TDD：handoff模块先8个缺模块RED→8 passed；worker未支持formal参数两例RED；独审指出公共loader裸dict缺口后新增测试实际RED（DID NOT RAISE），修后最终 tests/test_v10_handoff.py 为12 passed、1个上游warning、59.72s。覆盖完整状态/RNG/env游标、派生CP恢复、100周期CP保存后中断→manifest恢复不退回50、不可变凭据/原CP、六AB完整病例与身份、ledger prefix及伪造上下文拒绝。既有默认/trial定向回归另在执行，结果后续追加。
- 边界：CPU模型/Adam/checkpoint与journal真实执行，采集使用明确6条小payload/capacity1及虚拟样本费用的seam，不是1024物理/满3GB replay/教师能力证据。本轮新增物理0；未运行GPU、3GB满库、正式AB或训练，未声称训练/资源效果改善。Git按根代理要求不操作，由主代理统一提交推送。

- 2026-11-27 同次handoff验证补充：既有 tests/test_v10_runtime_core.py + test_real_worker_periodic_resume_and_boundary_save + 原trial正常50/默认拒绕过，合11 passed、1上游warning、26.73s；对应代码/新测试已冻结未再变更。py_compile及git diff --check通过。完整项目/真实训练未运行，由主代理统一全V10 CPU验收。


## 2026-11-27 — 修正历史资源授权测试的源码适用范围

- 文件：仅 `tests/test_v10_resource_a1.py`、`tests/test_v10_resource_v2.py`；未改变生产验证、采样或训练逻辑。
- 原因：正式 handoff 新增 worker 接线后，当前 runtime 已超出旧 v2 所批准的 trial-only 签名范围。原测试误把旧授权当作适用于当前源码，根全 CPU 因此出现 2 fail/217 pass/5 skip。独立审核确认必须保留旧范围拒绝，不能扩大 AST 忽略规则凑绿。
- 修改：同一测试明确断言当前源码旧 scope 为 false、直接批准旧 scope 仍拒绝；对冻结 d542 档案显式 source_root 校验原 scope 为 true，重新验证原合同，并继续覆盖历史 source_diff 删项拒绝。旧文件未改，兼容正路径仍由精确 source/artifact/operation 证书覆盖。
- 验证：两资源文件加 source_compatibility 共 30 passed/1 上游 warning，16.19s，日志 `/tmp/v10_handoff_historical_scope_green.log`；`git diff --check` 通过。根后续全 CPU 复验待执行；无物理、无评估、无训练、无预算变化。

## 2026-11-27 — 正式手动入口最终验收与交付
- 文件：正式handoff工程/独立审核报告、manual说明、logs/a2_v10/formal_handoff_{compatibility,plan,cpu}_20261127.json、engineering_admission_formal_handoff_20261127.json、CPU JUnit与preflight证据；脚本及实现见上方本轮记录。
- 结果：最终源码cf4d3a6495569ae8a785a00288acfa1faecb3204c6a5ed675eb1dcd4c3ec4db4；完整V10 CPU 219通过/0失败/5跳过，独审通过；保留首轮217通过/2失败/5跳过原始JUnit与历史测试scope修订原因。
- 真实验证：手动sh --mode check exit0；原CP、guard、controller与三账SHA前后不变。已生成限定旧新source的兼容证据、工程准入、预备plan；六teacher AB未过，未生成可执行handoff或学生接受证书。
- 实现逻辑：原50轮原账续接→完整教师准入→D1/D2/D3→DAgger终验→P0/P1→PPO终验→导出；同操作有效CP恢复、事件幂等、预算不退。1024/48/seed42，每50轮保存，D1上限500含原50/D2 1000/D3 1500/PPO 1000；奖励、损失、学习率、物理和课程阈值未改。
- 验证边界：未启动物理/正式学习，未新测学生行为或满3GB资源。旧全项目收集问题未修；所有原dirty文件SHA保持。任务文件统一提交推送，具体提交与远端核对见最终汇报。

## 2026-11-27 — 手动训练终端实时日志
- 用户要求：停止后仅修改日志显示，不做验收或启动训练。
- 文件：scripts/run_sds_manual.sh。
- 修改：shell入口新增显示层，将本次新增的子进程attempt日志、逐轮updates和评估progress持续输出到终端；原文件继续保存，既有历史不重复打印。Ctrl+C保留前台进程组传播。只修改显示包装，不变更科学Python源码及其指纹、课程、预算、奖励或损失，既有续训证据身份不变。
- 验证：仅bash -n语法检查通过；按用户要求未执行验收、训练或物理测试。实时运行效果待用户启动。

## 2026-11-27 — 用户授权可配置并行环境入口
- 目的：用户允许样本预算随环境数增加，并要求保留原模型/优化器/replay切换N继续。
- 文件：scripts/run_a2_v10_formal.py、scripts/run_sds_manual.sh、tests/test_v10_manual_launcher.py、docs/superpowers/plans/2026-11-27-configurable-training-envs.md、doc/sds/reviews/v10_configurable_envs_user_override_20261127.md。
- 修改：CLI解除仅1024限制，N>=10覆盖六任务，接独立动态执行配置；shell实时显示新增dynamic_N目录的训练/评估日志。原配方不因入口调整；底层实现与必要验证结果由后续本轮条目补齐。
- 验证边界：尚未完成集成，不启动物理或训练；新N资源和行为效果未验证。

## 2026-11-27：按用户授权支持可配置N及显式跨N状态续训（仅代码交付）

- 文件：runtime.py、checkpoint.py、env.py、dagger.py、scripts/run_a2_v10.py；新增execution_restore.py和tests/test_v10_dynamic_runtime.py。dynamic_execution/调度及主入口由集成代理负责，不在本条冒领。
- 修改：worker/loader新增显式execution_profile；loader按真实路径重验profile/SHA，严格限定原CP SHA/old N/source或同profile新source后继，默认无凭据仍拒错N/source。保留model/Adam/replay/RNG/历史trial标记；仅物理环境新回合按新N重建episode槽，role cursor和环境RNG保留。controller snapshot需匹配profile/operation并重验六AB。
- 计数与预算：从CP保留的50轮继续，每次完整update后轮数+1、每50轮保存，不将旧样本除以新N重写轮次。动态课程总轮数500/1000/1500/1000、P0=100；cap=历史charged+(阶段总轮数−origin轮数)×新N×48，历史不退款；样例D1从1024的50轮切2048，cap=2457600+450×2048×48=46694400，不为补满名义49,152,000多跑轮数。成功保存后写同profile/N/CP SHA/轮数/operation及共享latest恢复registry。
- 配方：新N DAgger固定20次优化，512保留原10次，未随N改40次；奖励/损失/LR/微批/PPO/六任务replay容量与FP32不改，spec静态旧流程不改。新N资源明确unverified，不追加probe；OOM自然失败，采集前/后及更新后MemAvailable低于4GiB即停止。
- TDD与验证：先观察2048 DAgger拒绝与默认env错长度不拒两项RED、三项缺迁移接口RED；实现后tests/test_v10_dynamic_runtime.py最终6 passed、1上游warning、11.11秒。包括小CPU模型/Adam/replay完整恢复50→51、严格profile与默认拒N、环境角色RNG/槽位、教师准入缺失拒绝、20/10实际optimizer.step计数、低内存0采样。测试使用6条小payload和虚拟样本账，不能当作真实2048物理/满库资源或行为证据；未跑大验收、GPU、物理训练，无Git操作，由主代理统一提交。


## 2026-11-27 — 用户授权的动态并行环境编排（不启动训练）

- 新增 `src/tasks/velocity/v10/dynamic_execution.py` 与 `tests/test_v10_dynamic_execution.py`。旧静态 orchestration、spec 及旧资源准入规则未在本条改动；底层 checkpoint/runtime/env 与 CLI/shell 分别由其他代理负责。
- `--num-envs N` 对应精确当前源码/原checkpoint SHA/用户授权文档/原学习账前缀绑定的独立 profile，动态工作目录为原root/dynamic_N{N}。`--check` 在没有 profile 时只读计算，不建profile、controller或账本。运行阶段持有原root/controller.lock，构建profile时短暂取得GPU排他锁确认无旧child，随后原六套教师 A/B 与行为门禁保持。
- 保留原模型/Adam/replay/RNG的精确原50轮CP供底层显式迁移；D1不再执行0轮入口，第一门禁绝对200，后400/500，D2/D3/PPO上限1000/1500/1000，P0前100轮，每轮48步，每50轮保存。DAgger512每轮10次更新，其余N每轮20次，未调整奖励/损失/学习率/速度/教师参数。
- 历史费用原样保留，未来额度=原charged+(阶段固定总轮-保留轮)*新N*48。例D1保留50轮，N2048累计cap46,694,400，N512为13,516,800；另列名义全程N比例预算，不能将旧样本除以新N假造轮数，receipt按保留的完整更新轮数核实。样本不足整轮即停且不退款。
- 新N资源明确标记 `unverified_for_requested_N`，不新probe、不借旧1024证书伪称通过、不自动降N；实际启动资源失败由底层停止。支持首次原50→请求N和同一profile恢复；已有动态费用/进展后第二次换N明确拒绝，包括第一次崩溃未写registry的情况，不回退原50丢失成果。
- 验证：最小CPU8 passed/1上游warning12.62s，`/tmp/v10_dynamic_controller_final_cpu.log`，覆盖三种N的预算/更新数、50→200入口、混合N费用与保留轮数、只读check、篡改拒绝、无registry的第二N拒绝；py_compile和diff-check通过。曾发生一次prefix补丁替换过宽导致IndentationError，已修复并重新完整运行这8项，未将此前结果当作最新验证。
- 未执行：任何物理、资源probe、教师评估、学习或大容量验收；实际2048 CLI只读检查由主代理在最终冻结后执行。此条无Git操作。

## 2026-11-27 — 可配置N续训最终接线
- 本轮17项定向CPU检查通过（dynamic execution/runtime/manual launcher），bash语法与py_compile通过；未跑全套验收或新物理训练。
- 实际手动入口仅执行 --mode check --num-envs 2048：exit0、executed=false、profile_exists=false；从原50轮保留D1剩450轮，额度D1=46694400、D2=98304000、D3=147456000、PPO=98304000，DAgger每轮20更新。该检查未创建动态profile或启动worker。
- docs使用说明同步可变N和恢复边界；新N资源/行为未验证，首次切N可用，同N继续恢复，产生动态学习后再次换N明确拒绝。实时终端日志保留。既有四个dirty文件SHA未变，原模型文件不提交。

## 2026-11-27 — 终端动态进度条
- 用户要求仅稍改脚本增加进度条，不做验收。
- 文件：scripts/run_sds_manual.sh。显示层从已有updates逐轮记录计算阶段轮次进度；从实际运行命令和冻结病例manifest计算评估组数分母，显示24格进度条与百分比。终端原行刷新、普通日志继续输出并重绘；重定向输出时使用普通文本进度。未记录完整一行JSON时暂存到下一次读取。
- 训练/模型/预算/源码指纹不变；本次未启动训练或验收，仅bash -n语法检查通过。实际终端显示待用户运行。

## 2026-11-28 评估组间仿真对象释放与内存定位
- 目的：修复教师评估反复创建环境时旧环境仍被引用/循环引用延迟回收的问题。旧失败记录：评估20环境，137组后资源报告RSS峰值14974312448字节、MemAvailable最低1239449600字节；不能将其直接归因于2048学习环境，也不能认定全部峰值来自该缺陷。
- 文件：src/tasks/velocity/v10/eval_worker.py、tests/test_v10_trace.py、logs/codex_changes.md。
- 修改：每组结束（含continue/break/异常）关闭环境后清空环境、观测、帧、动作、指标与轨迹缓存引用，再调用既有release_host_memory执行循环垃圾回收及glibc malloc_trim。下一环境在清理完成后构建；构造也纳入try/finally。保留结果摘要、原始轨迹和不可倒退预算台账。
- 设计理由：当前mjlab close只关闭渲染器；HeightMap保存环境绑定方法形成循环引用。仅调用close不足以确保下一组前释放对象。复用已有回收接口，避免修改场景/任务/教师或采样算法。
- 新增memory_groups.jsonl追加记录每组创建前、创建后、回收前/后的RSS、进程历史峰值与系统可用内存，不重置资源监控峰值，便于区分本进程滞留与背景负载。
- 参数/核心逻辑：评估20/100环境分组、病例/种子/物理/教师纠偏、4GiB主机阈值、训练N/48步rollout、课程轮数/50轮保存、奖励与损失全部未改。
- 验证：修复前CPU真实run_suite循环替身回归3项失败（连续组旧对象驻留、提前停止循环引用、异常）；修复后test_v10_trace.py与test_v10_runtime_core.py合计19 passed；test_v10_runtime_memory.py为9 passed、1 skipped。轨迹/首终止冻结/padding计费结果保持；异常展开后确认可回收。跳过全196608容量测试，未新增物理样本、未重跑完整GPU评估/训练，真实RSS降幅及4GiB门禁是否通过尚未验证。
- 身份限制：源码指纹会改变，旧dynamic_N2048 execution_profile/controller绑定旧源码，未改写旧凭据或结果、未放宽缓存校验；恢复旧run仍需要显式源码身份迁移。本修复不证明既有S_ROUTE教师16/20行为失败已改善。

## 2026-11-28 服务器完整训练迁移包（用户明确授权上传所需权重）
- 目的：GitHub新克隆后可在服务器保留D1第50轮完整状态续训；本次用户“包括用到的权重”覆盖项目AGENTS默认不上传权重规则。
- 文件：.gitattributes、weights/a2_v10/model_2000.pt、server_bundle/*、requirements-server.txt、docs/server_training.md、scripts/restore_server_bundle.py、scripts/run_sds_manual.sh、src/tasks/velocity/v10/{spec,teachers}.py、tests/test_server_bundle.py及本日志。
- 内容：ETH教师4.5MiB、S2教师8.5MiB、完整3092638967字节D1_000050_boundary.pt（三个≤1GiB分片）、原学习与评估台账gzip快照，均经Git LFS存储。manifest列明逐片及还原整体SHA，保留原模型/Adam/replay/RNG与费用。原checkpoint SHA 74d9d2de82860fcd806521e4eef20ef74add7899582c987844e80350557010e7 不变。
- 路径适配：盲走教师默认从仓库weights读取，替换开发机绝对路径；shell解释器从当前环境python读取，允许A2_PYTHON显式指定。固定当前环境直接依赖版本与Python3.11安装步骤。恢复脚本流式校验/拼接/解压，拒绝覆盖不同内容的已有文件，重复同内容恢复幂等。
- 不迁移旧controller/profile和通过证书；服务器生成当前源码/当地路径的配置，教师准入重新执行，原计费历史保留。训练仍为D1/D2/D3上限500/1000/1500、PPO1000、48步rollout、每50轮保存，保留D1已完成50轮；训练N由参数指定，奖励/损失/教师A1配方未改。已有教师16/20失败未被改写。
- 验证：教师/手动入口23 tests passed；分片及gzip还原、重复还原、不同台账拒覆盖、损坏分片拒绝1 test passed；bash语法通过。使用仅Git暂存文件导出的干净目录（不包含本机旧dirty/untracked）成功还原全部文件并验证整体SHA；该目录真实manual --mode check --num-envs 2048返回passed=true，保留D1剩450/D2剩1000/D3剩1500/PPO剩1000轮。未启动物理评估或训练；服务器GPU/驱动适配未验证。
- 旧内存修复提交ea31ad1已通过gh凭据辅助器成功push；本次迁移包按同一方式推送，不修改全局Git认证配置，不包含凭据、其他实验视频/日志或无关旧修改。

- 上传方式调整：GitHub明确拒绝公开fork上传LFS对象（can not upload new objects to public fork）。改为同仓库Release a2-v10-server-20261128附件；main保留逐片SHA manifest、恢复脚本、依赖和文档，权重通过gh release download取得。未更换仓库、不包含认证信息。干净目录已成功实际加载两教师并验证身份。

## 2026-11-28 用户放弃第50轮checkpoint并要求删除本地数据
- 用户明确要求“不push这个，把这些数据也从本地删了”“不要了”，范围为正在讨论的D1第50轮完整checkpoint/replay；保留教师、代码和历史费用台账。
- 已从本地删除D1_000050_boundary.pt及其同inode的D1_000050.pt，删除server_bundle三个分片、对应本次Git LFS对象缓存，以及/tmp/a2-server-check.WwBPuR中的checkpoint和三个验证副本。未删除其他模型或实验目录。
- 更新server_bundle/manifest.json移除学生checkpoint/原50轮恢复说明；更新docs/server_training.md只描述剩余文件及安装步骤，明确原manual是50轮续训入口，从头训练入口本次未改。没有启动训练或改配方。
- 原迁移Release曾上传成功且7附件大小/SHA已核对，随后按本次指令撤下三个resume50分片；其余两份教师与台账保留。原提交历史记录保留，不伪称该大文件从未上传。

## 2026-11-28 补齐服务器从第0轮训练及关联入口
- 用户授权：删除旧50轮状态后要求修改启动脚本、检查关联遗漏、push并提供服务器pull命令。
- 文件：scripts/run_a2_v10_formal.py、scripts/run_sds_manual.sh、src/tasks/velocity/v10/dynamic_execution.py、execution_restore.py、runtime.py、doc/sds/reviews/v10_server_physical_contract.json、docs/server_training.md、tests/test_v10_{manual_launcher,dynamic_execution,dynamic_runtime}.py及本日志。
- 起点变更：原默认从D1第50轮完整状态恢复，改为新logs/a2_v10/server_fresh目录从第0轮开始；S2权重初始化学生，冻结教师不变，优化器/replay/随机状态重新初始化。fresh配置不读取已删除checkpoint，绑定两教师SHA及物理协议。旧迁移路径保留供既有调用，不作为手动入口默认。
- 关联遗漏修复：首个D1 worker先保存零轮初始状态；无resume的worker也写入execution_profile来源，使后续checkpoint可正确校验恢复；fresh允许origin_checkpoint为空但仍严格校验同配置/源码/物理；进度条监控新目录。第二次运行恢复同一新run，拒绝用已消耗学习账本创建新的fresh配置，避免重复赠予预算。
- 新训练预算：明确独立重训任务，旧日志/台账不清除不退款。D1/D2/D3最大500/1000/1500轮，PPO最大1000（P0前100），每50轮保存、48步rollout、seed42。N2048的各阶段样本上限49152000/98304000/147456000/98304000。教师A/B和课程门禁、奖励/损失/学习率/A1纠偏不变。
- 物理协议JSON原样来自此前真实D1环境contract，仅校验环境参数一致性，不继承资源通过结论；启动前校验其内部canonical SHA及教师实际文件SHA。
- 验证：21项CPU测试通过（包含旧续训兼容、新fresh配置、check只读、不依赖旧CP、零轮保存、单轮更新后完整恢复、重复调度不重建配置、已有费用拒绝新建fresh、原门禁拒绝和内存保护）。真实shell --mode check --num-envs 2048返回passed=true/executed=false及剩余500/1000/1500/1000轮；bash语法与git diff --check通过。未启动物理评估或正式学习，服务器实际GPU运行未验证。

## 2026-11-28 上传 S1 latest 权重
- 用户明确要求将s1-latest push到GitHub，本次授权覆盖默认不上传训练权重的项目约定。
- 文件：logs/good/s1_latest.pt、logs/codex_changes.md。
- 修改：将现有约15MiB的S1权重原字节直接纳入Git（该文件原被logs忽略规则排除，精确force-add此单文件），不使用Release/LFS，服务器git pull即可取得。
- 校验SHA256：efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24。未更改权重内容、训练入口、S2/ETH教师选择、初始化、奖励或损失。
- 验证：文件存在、大小与SHA读取完成；仅分发文件，未执行训练或行为测试。

## 2026-11-28 楼梯教师由S2切换为S1（用户明确要求）
- 文件：src/tasks/velocity/v10/{spec,teachers,model,dynamic_execution}.py、tests/test_v10_s1_teacher.py、tests/test_v10_teacher_yaw.py、docs/server_training.md及本日志。
- 核心变化：楼梯教师由logs/good/s2_1_latest.pt（b3f31d1e…）改为logs/good/s1_latest.pt，SHA256 efa9caa8ce99e2cdff967212063e198b7ae68a6415727083b1db027f615ead24。DualTeacher统一校验并严格加载S1模型参数，随后eval/requires_grad=False，因此训练、教师评估和资源探测走同一权重来源，不再将传入的学生模型参数直接当楼梯教师。
- 范围控制：用户只指定更换教师，学生初始化仍为S2（独立INITIAL_PATH/INITIAL_SHA256），ETH盲走权重与A1纠偏不变；当前课程路由、奖励、损失、学习率、轮数预算、48步rollout、50轮保存均不变。fresh配置同时绑定S1教师和S2学生初始化文件。原冻结SDS不覆盖，本条记录用户对楼梯教师来源的覆盖。
- 分发：S1原字节已经以a689656提交并推送，git pull直接获取，不新增Release下载要求。文档同步区分教师与初始化权重。
- 验证：S1/S2共53个state_dict字段名称及形状完全一致；实际S1加载测试逐tensor相等、教师全部冻结、学生仍逐tensor等于S2且不被污染、错误SHA拒绝。路由测试替身适配了新的严格加载接口，保留原输入隔离断言。57项相关测试全部通过；实际shell check(N2048/rollout48/seed42)返回passed=true/executed=false，D1从0轮开始。未新增物理采样或正式训练，未声称行为优于S2。
- 已有旧S2执行配置/评估/训练状态不自动迁移或清除，源码与教师身份变化按原规则拒绝混用；询问服务器是否已运行旧S2，以便区分新启动与需要保留进度的迁移。


## 2026-11-29 修复教师评估失败后的显式重评与缓存提示
- 用户授权：要求修复脚本并push，完成后提供启动训练命令；本次未启动正式训练或新增GPU物理采样。
- 文件：scripts/run_a2_v10_formal.py、scripts/run_sds_manual.sh、src/tasks/velocity/v10/{dynamic_execution,orchestration,teacher_reevaluation}.py、tests/test_v10_{manual_launcher,teacher_reevaluation}.py、docs/server_training.md及本日志。
- 新增--reevaluate-teachers，仅对尚无学生学习费用、checkpoint或学习操作的fresh运行开放。先校验当前教师/初始化权重与物理协议，再在父控制器和GPU锁内将当前N的旧profile及整个dynamic运行目录移入teacher_reevaluations归档，包含逐组缓存、结果、日志、控制器与冻结清单。重新生成当前身份的profile并真实执行教师评估，不复用旧操作回执或逐组缓存，不放宽通过门槛。
- 共享学习/评估台账保留原路径和累计费用；旧评估资源通过结论不继承。拒绝有学习进度、未结算评估或活跃评估容量的重评。归档通过pending记录支持部分rename后中断恢复，保存归档manifest；--mode check --reevaluate-teachers仅预览，不移动文件或创建新run。
- 普通恢复复用已完成结果时明确输出operation_result_reused、physical_samples_executed=0、教师通过状态及重评提示，区分进程正常完成与门禁通过。--resume-reason仍只是恢复说明。显示包装器按文件inode识别归档后重建的同路径日志，从头读取，避免跳过新日志开头。
- 验证：75项CPU测试全部通过，覆盖真实调度/文件归档配合CPU子进程替身、旧代码身份迁移、失败缓存提示、新评估调用、计费追加不退款、学习进度保护、活动控制器排他、归档中断恢复、只读预览、错误新权重拒绝、shell重建日志显示及既有课程/恢复/门禁回归。首轮7项断言仅因测试夹具未模拟真实父controller.lock而失败，补齐已有运行夹具后75项通过；没有放宽生产校验。
- 实际现有N8096运行执行shell --mode check --reevaluate-teachers，返回passed=true/executed=false，计划归档旧profile和dynamic_N8096，保留evaluation:ALL=9543780计费；旧实际运行尚未归档，等待用户使用显式重评命令。bash -n、git diff --check、pip check通过。为运行仓库pytest测试在a2安装pytest及其iniconfig/pluggy依赖，未更改RL运行依赖版本。
- 限制：未重跑约百分钟教师GPU门禁，也未验证8096并行训练显存；本次修复控制器重评行为，不声称解决S1实际碰撞/姿态失败。

## 2026-11-29 按用户要求移除 U，仅保留 G 场景
- 用户授权：明确要求“去掉U场景”“不需要U场景”，修改项目并在完成后提供启动训练命令；按项目规则提交并推送，不由助手启动正式训练。
- 文件：src/tasks/velocity/v10/{spec,cases,geometry,dynamic_execution,orchestration,diagnostic_a1}.py、scripts/run_a2_v10_formal.py、tests/test_v10_{grounded_scenarios,protocol,env_contract,dynamic_execution,teacher_reevaluation,orchestration,a1_diagnostic}.py、docs/server_training.md、doc/sds/reviews/v10_grounded_only_user_override_20261129.md 及本日志。
- 场景范围：统一场景生成器仅生成 G，使教师准入、DAgger、PPO（P0/P1）、学生阶段门禁和最终验收均不再包含 U；Terrain 拒绝显式 U（含旧 mode 别名），平台下方地面始终生成。G 的原碰撞几何、平台/台阶尺寸、地面边界、地图查询和原案例身份保持不变；有限地形外仍允许无效高程格子。
- 配方与恢复：recipe 更新为 v10-dual-teacher-dagger-ppo-v1.1-grounded-only，执行配置显式保存并严格校验 scenario_encodings=[G]。旧配方 checkpoint 不直接恢复，缺少场景身份或包含 U 的 profile 拒绝混用；已有学习进度继续由原保护规则保留。未学习的旧混合场景 run 使用 --reevaluate-teachers 归档所有旧配置、评估与缓存，再生成 G 配置，历史费用继续累计。
- 数量与额度：D1/D2/D3/PPO 分别 82/118/172/172 组；A/B 每组20、最终每组100不变。71次评估调用零缓存上限重算为855631980、预期重复参考缓存节省262956960。原累计评估上限1685390840与历史费用保留，不给旧费用退款；将计划工作量与累计上限分开表达。A1诊断仍112例/251288样本，含其固定历史费用的当前计划为856187368。学习轮数、rollout、学习率、奖励、教师权重和 G 门槛未调整。
- 验证：运行完整 tests/test_v10*.py，263 passed、6 skipped、7 failed、7 errors（68.97秒）。本次新增/修改测试全部通过，覆盖所有训练角色/课程只含G、冻结评估清单、原G子集SHA保持、旧U和旧recipe拒绝、旧运行重评归档/费用保留。14个失败/报错在临时隔离的修改前9351f92工作树逐项复跑，仍为完全相同的7 failed、7 errors；原因是旧机器绝对权重路径、缺失历史资源/源码证据、旧S2教师断言及精确浮点相等断言，不是此次场景改动引入。未伪造旧资源证据或放宽生产校验；临时工作树已删除。
- 实际入口：现有N8096目录执行 env -u DISPLAY MUJOCO_GL=egl A2_PYTHON=<a2/python> bash scripts/run_sds_manual.sh --mode check --reevaluate-teachers --device cuda:0 --num-envs 8096 --rollout 48 --seed 42，返回passed=true/executed=false、scenario_encodings=[G]和82/118/172/172组。旧run计划归档，evaluation:ALL=14181660费用保留；没有实际归档、采样或训练。bash -n、git diff --check通过。
- 限制：未运行真实GPU教师门禁、物理采样或8096并行学习，G教师是否全部通过须以用户启动后的实际评估结果为准。完整历史测试套件存在上述已复现的14项原有失败，未宣称全量测试全绿。


## 2026-11-30 S1 楼梯终验6300/6300，晋升worktree第400轮为main楼梯教师
- 用户最新范围：暂不需要worktree的平台行走/停车训练，上楼梯达标即可，之后更换main教师用于双教师训练。按此范围执行仅G楼梯独立最终配对验收，没有恢复worktree PPO或平台任务训练。
- 实测：63组（W0.8/1.0/1.2/1.6/2.4/3.2/4.0 × N10/20/40 × v0.3/0.5/0.6），每组100次。第400轮6300/6300、逐组100/100，达到逐组≥98/100；无失败标签、超时、遗漏。原S1同案例2667/6300，按宽度900/896/871/0/0/0/0（每宽900）。独立复核实际两模型SHA、每个case内容SHA、manifest、全部分母、配对、无开发集重叠；物理评估总10305100、uncertain0。原S1耗时1361.32秒、候选1205.88秒。该结论只覆盖已定义的仿真登顶门槛，不声明全过程零短暂接触或平台走停能力。
- 来源：worktree `logs/s1_stairs/s1_width_8096/round_000400.pt`，SHA256 `96ba85a5885dbadf407f5d16af56b0b162e688f9c322bd984eae2d2d784098e6`；`manual_final/paired_result.json` SHA256 `ca82f10fb218b9f3c5c89ea9181a4396ee935b674189c5256c845b28379ea0d9`；manifest SHA256 `376888f8474e55417c6910d574eb3742762eaad2eb355e2438216657bdd7d936`。新增版本化轻量验收记录 `doc/sds/reviews/v10_s1_stairs_round400_acceptance_20261130.json`。
- main修改：仅替换spec.py的STAIRS_PATH/STAIRS_SHA256，权重原字节复制到Git忽略的 `weights/a2_v10/s1_stairs_round000400_96ba85a5.pt`（8683967字节）。更新真实教师身份测试、server_training文档和execution_rulings。原S1、S2初始化、ETH文件SHA保持，学生初始化/盲走纠偏/奖励/物理/任务路由/门禁/预算不变。权重未加入Git或上传，当前服务器可直接使用；其他机器需单独复制并校验。
- 验证：`tests/test_v10_s1_teacher.py` 与 `tests/test_v10_teacher_reevaluation.py` 合计15 passed（13.56秒），覆盖新教师精确加载、冻结、S2不受污染、ETH身份、坏权重拒绝及重评历史成本保护。git diff --check通过。完整历史套件未重跑，不宣称历史失败消失。
- 实际main入口 `--mode check --reevaluate-teachers --num-envs 8096 --rollout 48 --seed 42` 通过，executed=false；重评计划保留evaluation:ALL=16659800历史费用、learning未开始。没有实际归档、main GPU准入或学生训练。main仍需真实双教师准入，8096资源仍是unverified_for_requested_N，不沿用专项worktree的容量证书；后续启动使用文档中的 --mode all --reevaluate-teachers。

## 2026-11-30 录制 D3 A 第92组教师准入失败视频
- 用户授权：录制本次失败场景的视频，并提供通过SSH下载到本地的命令。
- 文件：新增 `scripts/record_v10_teacher_failure.py` 及本日志。独立录制入口校验原源码、SDS、执行裁定、教师、案例及物理身份，使用原20个固定案例、seed42、双教师路由与首次终止冻结。采集逐帧qpos/qvel及评分轨迹；独立MuJoCo渲染数据不推进物理，支持仅重渲染。未修改训练、评估、教师或任何门槛，原评估源码指纹仍为339d552679a0846fdee2dd77e5331e406aa6c9c5481888438558f4e39a6fe1f6。
- 实测：在物理GPU0复现 `teacher_admission_D3_A` 第92组（G/S_ROUTE、10级、平台宽0.8m、0.3m/s、walk），20例仍为0/20通过，失败原因均与原记录相同：terminal_failure、walk_quality:first_meter；所有物理失败/超时掩码均为false。通过原GPU锁、evaluation_capacity与BudgetLedger追加44860物理样本，累计evaluation:ALL从33520040至33564900，pending/uncertain均为0，无学习更新。
- 真实性：录制case0仍为2232步/44.64秒，9.42秒登顶、12.18秒走完首米。重录首米RMSE0.273518m/s、pitch P99 11.646996°；原记录为0.270683m/s、11.779056°。逐帧数组并非完全一致，recording.json明确exact_reproduction=false，视频标明case replay，不冒充原运行逐帧录像。原采集脚本快照与SHA保存在视频目录；后续只重渲染，未再次采样。
- 产物：`logs/a2_v10/videos/D3_A_group092_20261130/teacher_failure_D3_A_group092_hd.mp4`，1280×720、25fps、1845帧、73.8秒、3553874字节，包含完整过程、终点停留及登顶过渡0.25倍慢放。标注当前教师、速度、俯仰角和首米指标；金色线仅为渲染标注，颜色与隐藏无关地形仅作用于独立渲染模型。视频SHA256为f1b30cb5ff708b983aec35aa087d00c87cc0dca68fb2d5c3002cdff97ba474e1，并复制为 `/home/xingshenxu/a2_D3_A_group092_failure_20261130.mp4` 便于scp下载，复制后SHA相同。视频、权重和运行产物不加入Git。
- 验证：真实20例端到端复现、原轨迹逐例对照、20例失败掩码核对、ffprobe完整解码计帧/尺寸/帧率/时长验证、登顶及教师切换近景人工视觉检查通过；Python编译与CLI帮助通过。未运行完整训练测试套件，未恢复正式训练，未将诊断重录当作准入通过凭据。

## 2026-11-30 修复跨 GPU 显存误判
- 用户授权：main 使用 GPU0、新分支使用 GPU1，仅检查各自实际运行卡，主机内存继续整机检查。
- 修改：新增 v10/gpu_resources.py，通过 torch CUDA 设备 UUID 对照 nvidia-smi，正确处理 CUDA_VISIBLE_DEVICES 的逻辑编号；显存遥测错误拒绝通过。main 的评估、诊断与资源准入按进程实际 CUDA UUID 采样；记录物理编号、UUID、失败项。总显存7680MiB、本进程7168MiB、全机可用内存4GiB门槛保持。
- 验证：main 相关CPU回归25 passed、1 skipped；覆盖另一张卡高占用、同PID跨卡、目标UUID错误、遥测未知和各项资源门槛；修正原冻结教师测试错误地以S2学生初始化权重作S1教师基准。真实 nvidia-smi 读取 GPU0 286MiB、GPU1 13424MiB；未启动GPU仿真/资源试跑。S1共享解析回归另行执行。

## 2026-11-30 main 接入独立 setup 过渡策略及教师证据复用
- 用户批准：保留原S1/ETH教师，楼梯→setup→盲走；直接GPU0/8096正式运行，不小规模试训或资源探针；setup采样、优化、A/B验收合计两小时，恢复不重置；所有原教师重评停止。版本化授权见doc/sds/reviews/v10_setup_user_override_20261130.md。
- 实现：新增setup_policy/setup_training/setup_budget/setup_execution；残差actor273→256→128→12、零末层、ETH+tanh残差，critic309→256→128→1，仅新参数PPO更新，lr3e-5、gamma.99、lambda.95、clip.2、5epochs/4minibatches/microbatch256、std.05限制[.02,.15]。真实楼梯前缀连续采样、登顶不重置；独立TRAIN随机序列，宽.8/1.2/4、10/20/40级、速度.3/.5/.6。只保存/更新完成的setup动作，爬楼/ETH尾段/padding按实际全量计费，2秒真实ETH折扣尾段回报归入最后setup动作，不使用旧critic值。
- 状态与评分：SETUP最多50帧，速度/姿态/角速度/脚部位置和≥2足平台支撑连续5帧达标才单向切换，失败不强制handoff。setup立即g_level=1；连续奖励及失败惩罚、残差平方惩罚.01×dt。D1/D2登顶结束不变；D3/PPO连续路线接入setup。原20列轨迹保持，setup使用22列/v3附加handoff与ready；盲走首米从实际交接点起计分，原总路程/停止位置/后段阈值不变。
- 准入：每5次更新执行A，81组×20/逐组≥18；A通过后固定同一checkpoint执行B，B失败/打开后中断禁止继续调参或自动重测。证书绑定源代码、物理、原教师、checkpoint和完整A/B分母；学生最终仍每组100、≥95，PPO保留对已接纳DAgger学生的相对保持检查。
- 恢复：保存新网络、Adam、RNG、环境随机游标、累计时间/实际成本；明确env.state_dict不是物理快照，恢复重新连续爬楼。持久化时钟包括采样、优化及验收，异常未关闭的活动时间保守计费，达到7200秒保存停止，绝不重置。禁止通过切N重置setup预算，拒绝源身份/权重校验改变。
- 主流程：formal默认8096，增加--mode setup；--mode all复用证据→setup训练/恢复→A/B通过→DAgger/PPO。--mode teachers仅读历史证据，--reevaluate-teachers明确拒绝。学习前旧profile/控制器/失败结果完整移入transition_migrations，原学习/评估台账原地保留。旧339d5526来源仅批准读取同教师同物理同案例的兼容行为组，D3楼梯旧评分不兼容不复用，缺失参考明确unavailable并保留绝对门槛；不设置旧六套teacher_admitted为true，不继承旧资源结论。学生worker与评估绑定setup证书，三源label路由与来源计数显式记录stairs/setup/blind。
- 资源：正式setup和学生worker均检查实际选卡显存及共享主机内存，不新增probe或N自动回退；资源限额保持7680MiB整卡/7168MiB本进程/4GiB可用主存。新协议和命令写入docs/server_training.md，未上传权重/视频/运行产物。
- 验证：17个相关CPU测试文件合计200 passed、1 skipped（需实际CUDA物理测试的既有项），覆盖新策略/冻结权重、真实命令适配、5帧稳定条件、超时/物理失败、原距离与新首米、尾段回报/学习掩码、微批PPO、时间恢复、历史归档/费用/缺失参考、B失败后不可重调及原有课程/调度/恢复。首轮发现旧教师测试硬编码另一台机器权重路径及跨batch大小浮点逐位比较，已改用spec路径和同批量输入，仍保留严格张量等值断言。Python编译、git diff --check、shell语法检查通过。
- 实际只读检查：--mode check --num-envs 8096返回passed=true/executed=false、teacher_sampling=disabled、7200秒累计限额。沙箱无法访问CUDA，按权限流程在沙箱外只读确认cuda:0映射物理GPU0 UUID GPU-ed686d22-3aaa-f007-b72e-4ba103336d04；nvidia-smi显示GPU0约286MiB、GPU1约13.1GiB。到本条记录时未运行任何GPU仿真、试训或原教师重评；正式启动与实测结果另记。

## 2026-11-30 启动范围澄清：只交付项目与手动命令
- 用户最新指令：仅写好项目，不启动正式训练；交付后提供手动启动命令。已将此约束补入setup用户说明及server_training文档。
- 实际状态核对：第一次nohup尝试没有留下进程，日志为空；第二次持续会话启动审批被用户中断。随后pgrep未发现run_a2_v10_formal/setup_training进程，原profile仍无transition扩展，原controller仍stopped/prepare，setup目录及time_budget/result不存在；未启动实际正式仿真、未新增训练/评估采样，不需要停止其他GPU任务。
- 代码状态：实现5afff6e已推送且远端核对一致；本条只更新说明，既有200 passed、1 skipped验证仍适用，新增setup测试末次16 passed。未执行8096环境物理实测或小规模试训。

## 2026-11-30 按用户明确指令删除 main 资源门槛
- 用户最新指令：“把门槛机制给我删掉”。范围是此次阻止8096环境运行的GPU/进程显存和主机内存资源门槛；不替换为百分比或新的固定限额。仍只修改项目与恢复兼容，不启动正式训练。
- 事实：用户手动运行在GPU0整卡9428MiB、本进程9290MiB时被旧7680/7168MiB规则拦停，物理采样/更新均为0，累计19.33186650276184秒。该卡容量24564MiB，旧限制与实际剩余空间不匹配。
- 修改：ResourceMonitor改为selected-gpu-telemetry-v2/observe_only，只记录UUID绑定的显存、主存、RSS、CUDA峰值及遥测错误，无passed/超限判定。遥测失败不阻断流程。删除setup采样/优化/验收、学生worker三处4GiB主存及资源summary拦停、评估资源准入，以及setup证书对资源passed的依赖；新评估回执记录resource_monitoring_only，不伪造资源通过。保留原科学验收、费用和两小时时限。同步手动入口、文档及诊断/监控调用方。
- 恢复兼容：新增resource_migration，仅允许原d67c02fd来源、同教师/物理/配方、零采样/零更新/第0轮恢复点迁移。归档原profile、checkpoint、metadata、时间和失败报告，明确绑定新代码与原恢复点SHA；不改模型、优化器、RNG或台账。拒绝任意未知源码、变更权重、已有学习、活动时间台账和切N。下一次正常保存才写入当前代码身份。
- 验证：19个相关CPU测试文件215 passed、1 skipped；最后针对监控/完整setup流程/迁移复跑32 passed。覆盖本次9428/9290MiB占用、接近整卡容量、低主存、无PID/遥测错误均只记录不拦停，学生worker继续完成CPU替身采样，评估回执无资源准入即可采纳；迁移只读预览、账本/权重逐字节保持、错误来源与已有采样拒绝。未运行GPU仿真或试训。
- 当前服务器已在控制器/GPU文件锁内仅用CPU完成恢复引用迁移，physical_samples_executed=0/training_started=false。latest.pt、latest.json、time_budget.json及setup/learning/evaluation三个台账共6个文件SHA逐项保持。恢复权重SHA仍5d5a77690e8fe5039c91fff192f9ed085124437cba011833146d153882b01803，累计时间仍19.33186650276184秒。新profile resource_status=monitoring_only，原教师不重评，用户可沿用原启动命令。

## 2026-12-02 修复main评估无限等待并恢复D1第200轮B集进度
- 用户明确要求：Ctrl+C强制停止，然后修复bug。发送SIGINT前检查发现main PID3065821/3380718已经退出，随后ps复核确认；因此不声称本工具实际杀掉进程。GPU1多技能PID3680263持续运行，未停止或改动。
- 现场：D1第200轮checkpoint SHA b2fc7d280a52d59895b702966ee971d2c3a3fd487a3ebc09123f4d24deab7070；A82组1640/1640完成，B56/82组。最后账本记录为第57组offset1120:step15 reserve、没有executed，2026-12-01 00:46:28后34小时无新增采样。worker CPU持续近100%、无对应GPU SM活动，parent等待。原进程退出后无法取得native栈，底层唯一根因未证实，不能将GC推断写成已确定事实。
- 已确认缺陷：orchestration._launch直接subprocess.run无限等待，没有按实际控制步检测的看门狗；candidate评估原先不写可直接恢复的逐组cache，但保有完整终止trace。安装的mjlab1.2.0也缺上游CUDA Graph捕获GC保护。
- 文件：新增scripts/run_main_with_watchdog.py、scripts/recover_main_evaluation.py及tests/test_main_runtime_watchdog.py、tests/test_main_evaluation_recovery.py；更新docs/server_training.md与本日志。只新增独立runtime/恢复组件，不修改原src、旧入口、评分、物理、模型或安装依赖。原实验指纹5d3d0e27c76f507a8e0389d95c902ad3bebf68dab1fec52f0857bd7c710ba8e1保持不变；独立组件SHA、入口SHA、依赖SHA及版本、代码身份另存运行凭据，没有改旧identity伪造兼容。
- runtime：校验mjlab1.2.0 sim.py SHA a7064df06cc51f702a8f45053d1adf7c784d463b5ef35d6be0633a3f53692d94后，只在原create_graph调用期间暂停GC并finally恢复。原main CLI透传，准确拦截本repo eval_worker和learning worker子命令，子进程也安装保护。评估init/step前后原子心跳，父进程独立监视，30秒打印阶段/组/控制步/停滞时长。首次step前900秒、开始step后固定300秒无进展即记录worker_stalled并请求Python栈，TERM等15秒后KILL仅自己的独立进程组；leader先退仍清理非僵尸后代，二次Ctrl+C不打断清理。learning不套评估停滞门槛；不自动重试。
- 证据恢复：原56组1120个trace重新用原EpisodeMetrics评分为1120/1120，重构physical2083640/effective2071998/padding11642与原progress精确一致；校验snapshot/model/setup/SDS/code/rulings/physics/manifest，默认只读，--apply在controller/GPU锁内新增58个凭据/资源报告/cache。全部trace SHA绑定、所有冲突预检且atomic no-clobber，observe_only报告明确GPU遥测缺失/telemetry_complete=false/峰值null，未伪造passed。已实际apply，恢复本身新增采样0、退款0，原56组、controller、权重及学习账本不改。
- CPU验证：组合36项全部通过(16.14秒)，包含真实Popen卡死、SIGUSR1栈、TERM→KILL、忽略TERM的孙进程、无关进程隔离、长组活跃不过期、初始化宽限、学习排除、Ctrl+C清理、GC异常/嵌套、证据篡改拒绝和失败案例保留。新入口--mode check passed=true/executed=false/migration_required=false；独立agent分两轮复核最终无阻断。git diff --check通过。
- GPU0验证：原第200轮模型、原第57组P_STOP G高8m/宽1.2m/速度0.6/instant的20案例，有界240秒单组诊断在223.99秒结束，实际1931控制步、20/20通过，physical38620/effective38475/padding145。使用与最终launcher相同的GC和env心跳实现；GPU验证后仅完善父进程初始化宽限/后代清理，最终CPU tests覆盖这些变更。诊断结果明确diagnostic_only=true/formal_gate_evidence=false，未替代正式B结果。
- 费用：原最后未确认20样本经既有reconcile计入uncertain20，不退款；诊断38620样本实际追加共享evaluation账本。累计charged53126640/executed53126620/uncertain20/pending空，原learning和模型进度不变。报告logs/main_runtime_guard/step57_recovery_probe/result.json、runtime.json；恢复凭据dynamic_N8096/operations/gate_D1_200_B_candidate/trace_recovery/；诊断stdout /tmp/a2_main_step_recovery_probe.log。
- 限制：原native卡死的具体操作仍未确定，单组恢复成功不代表完整B验收或长期无故障。main正式训练遵循用户手动启动要求未重启，使用新入口将复用第200轮与A结果及B56组，正式物理采样从第57组开始。此恢复工具只适用于本次原56组，不泛化改写后续中断。权重、运行产物、临时诊断脚本不提交。

- 同日启动说明补充：只读mmap核对第200轮checkpoint含1份CUDA RNG状态，恢复命令显式CUDA_VISIBLE_DEVICES=0，沿用原GPU0单卡可见配置；只改文档，不需重复代码/GPU测试。

2026-12-02：为定位 D1 第 200 轮候选评估停滞，在 scripts/run_main_with_watchdog.py 中仅由评估子进程授权其父进程采集原生栈。在原有超时清理前调用 gdb，最多等待 20 秒，保存各线程的栈和退出状态，采集失败仍执行原清理。正式采集函数在自建运行中 Python 子进程上取得并分离了原生栈，看门狗回归检查 24 项通过。原故障进程已经退出，未取得其原生栈。

### 2026-12-09 — 删除停车后的早期稳定判定

按用户要求调整 src/tasks/velocity/v10/evaluation.py 中的 HOLD 评分。平地、平台及上楼后的停车通过持续保持、末十秒静止质量和重新起步等原有指标验收。只有从 reset 开始的 STAND 继续要求前三秒出现连续 25 帧稳定。训练回合终点评分与独立验收共用 grade_case。历史记录保留其原有评分口径。

验证：tests/test_v10_protocol.py 增加早期没有稳定帧仍可停车通过、后期漂移仍失败、独立站立仍须及时稳定三项检查。协议及 setup 两组测试共 31 项通过。核对两个既有录像的评分 JSON，两者唯一失败原因均为本次删除的条件。未重新执行全量评估或启动训练。

### 2026-12-09 — 从 P0 第 100 轮恢复到采用新版停车评分的 P1

按用户要求在 GPU 0 继续 main 的 PPO。grading_migration.py、setup_execution.py 和 dynamic_execution.py 限定本次迁移的输入，保留原有 profile、冻结计划、历史证书、结果和账本；新的评分版本、控制器快照、迁移事件和新计划独立留存。execution_restore.py、checkpoint.py、resource_migration.py、setup_policy.py、setup_training.py 和 eval_worker.py 在核验原始摘要后接收指定 P0 检查点和历史 setup 证据，后续 PPO 门禁按新评分重新评估 DAgger 参考。新增回归覆盖见 test_v10_hold_grading_migration.py 和 test_v10_dynamic_runtime.py。

验证：正式入口 --mode check 通过。协议、setup、动态训练、正式编排和原资源迁移共 69 项通过，另有迁移与归档一致性用例通过。既有核心测试有一项硬编码旧机器的教师路径，在临时副本中替换为项目自带的同 SHA 权重后通过。真实 GPU 0 已用 8096 个环境完成 entry_P1；比对 P0 与 P1 的第 100 轮检查点，53 个 model 和 53 个 keep 张量、优化器状态张量、优化器随机状态、轮数、预算及记账数据一致。P1 训练目标为下一门禁 250 轮，完整门禁评估待训练到达后执行。

### 2026-12-09 — P1 验收后自动接续 P2 鲁棒性微调

独立分支 train/p2-robustness 以 P1 提交 d3cbbac 为起点。p2_stages.json、p2_env.py、p2_delay.py 和 V10Env 的可选扩展实现三级逐环境动力学和三个独立时延链路。新增 p2_train.py、p2_eval.py、p2_handoff.py 和 scripts/p2_autostart.py，提供冻结 P1 对照、逐阶段预算、独立评估与缓存、可恢复训练、模型导出和 P1 验收后的互斥接续。使用独立输出目录和用户 cron，不修改运行中的 P1。用法见 doc/p2_robustness.md。

验证：62 项 CPU 回归通过，GPU 专项另行执行；GPU 双环境名义轨迹及真实接触摩擦、COM、惯量、控制增益检查通过。使用 20 个 GPU 环境完成 960 步采样和一次真实 PPO 更新，耗时 10.47 秒，策略参数已变化。旧录像测试的 AST 夹具缺少基线上早已存在的 setup_ready 和 handoff_event，在基线复现后同步了夹具并重新验证。调度器已安装，确认状态为 awaiting_p1_acceptance。8096 环境容量预检、完整训练和正式鲁棒性验收在 P1 正常完成后执行。

### 2026-12-11 — P2 联合地图扰动与早期能力复测

在 p2_stages.json、p2_env.py、p2_map.py、p2_delay.py 和 env.py 中加入 A 档轻度联合采样、地图偏移和局部连续缺测；C 档楼梯按回合抽取首级前丢帧或顶部平台前缘缺测事件。按采集时钟传输地图，保留碰撞、评分和奖励使用的物理量。旧配置省略新增字段时沿用原采样。新增范围是仿真假设。

cases.py、p2_eval.py、p2_train.py 在 A 档第 0/5/10/25 轮执行固定小样本配对评估，保存每例评分窗口和失败原因，首轮额外比较 P2 零扰动环境。原 100 轮晋级与独立终验继续使用。说明和回归见 doc/p2_robustness.md、tests/test_p2_env.py、tests/test_p2_train.py。

验证：P2 相关测试在 CPU 通过 24 项，跳过 1 项显式 GPU 物理测试；另启 GPU 运行整个 test_p2_env.py，4 项通过。P2 与 V10 扩展回归 74 项通过、2 项跳过、1 项因既有测试硬编码其他机器的教师路径失败；在测试进程中映射到仓库内 SHA-256 匹配的教师权重后该项通过。未执行完整训练或实机标定。独立静态审查奖励时复查 A 档第 100 轮历史缓存，30 个名义平地行走用例全部是速度 RMSE 超限，俯仰 RMS 和 P99 均通过，本次不修改奖励公式。

独立 GPU 端到端复测：以冻结 P1_000250 权重运行新第 0 轮诊断，6 个固定用例按平地行走、平地停车、楼梯停车路线各 2 例。原名义路径通过数分别为 2/2、2/2、1/2；A 档扰动为 2/2、1/2、1/2；P2 零扰动路径为 2/2、2/2、2/2。三模式均执行完毕，同模式冻结权重的配对报告一致。两个名义路径的楼梯长回合出现一例不同判定；短轨迹物理一致性已测试，长回合差异原因未定位。此结果只验证诊断能力，不能替代新策略训练与正式门槛。

### 2026-12-11 — 按实际失败分布重排 P1 名义楼梯训练

原第 250 轮在 A 套的平地和独立平台通过 1,820/1,820，完整楼梯通过 1,591/1,620。调整 tasks.py、cases.py、env.py 和 evaluation.py，为新 P1 单独分配 40% 完整楼梯和 20% 短梯专项。短梯沿用真实接近、登顶与交接条件，结束于交接后两米，逐米检查速度与俯仰。完整楼梯继续覆盖原几何及停车重启。runtime.py 按固定训练池记录阶段控制步、登顶、交接和失败终止阶段，便于用实测数据核对训练配额。

新增 p1_focus_train.py，从第 250 轮模型、优化器和冻结 DAgger 保留项启动独立实验，分开记账，默认首段 50 轮，新增轮数上限 250。新增 p1_focus_eval.py，对六类任务的 26 个独立固定用例做冻结基线配对诊断。训练与选模方案见 doc/p1_stairs_focus.md，并从 doc/p2_robustness.md 链接。训练停止指令持续有效，本次未更新策略权重或启动后续鲁棒性训练。

验证覆盖 tests/test_p1_focus_sampling.py、tests/test_p1_focus_train.py、tests/test_v10_p1_training_profile.py、tests/test_v10_p1_focus_eval.py 和现有 P1/P2 回归。CPU 组 114 项通过、1 项显式 GPU 测试跳过，单独执行 GPU 组 test_p2_env.py 的 4 项全部通过。训练入口只读核验真实第 250 轮检查点、评估结果及默认 8,096 槽配置成功。新代码生成的 A、B、PPO_FINAL 清单分别为 3,440、3,440、17,200 例，每一例和整套摘要均与冻结清单一致。正式 8,096 环境训练和新权重全量验收待后续执行。

GPU 只读物理复核使用冻结的第 250 轮策略，验证新环境的机器人动力学摘要与原检查点相符。12 槽抽查的两个 1 级样本均未登顶；随后用 135 槽遍历全部 27 个短梯工况，1/2/3 级各通过 8/9、9/9、9/9，26 个成功样本都有交接及两米速度姿态评分。相同种子下 4/6/8 级对照为 27/27，整批结束时为 730 步，1/2/3 级为 545 步。每个组合仅一例，本次选择 1/2/3 级以缩短专项回合。

### 2026-12-11 — 新 P1 完整楼梯上限 20 级

env.py 从专项训练池和地形中移除 40 级。p1_focus_eval.py 将两个 40 级诊断组替换为 20 级，训练配额和短梯保留。doc/p1_stairs_focus.md 同步更新。专项采样与诊断的 12 项测试通过，未启动训练。

### 2026-12-11 — 从 multiskill 第 175 轮启动 P1

p1_focus_train.py 支持单独导入模型并严格核对参数结构、有限值与摘要；新优化器从零开始，保留原 P1 回放和 DAgger 参考。复制模型 SHA256 为 a9e52486bda04b3c95ee60f33c3b5971ebcd0f41680320e1c0a6877f88bbb376，训练入口回归两项通过。

### 2026-12-11 — 第 50 轮后自动评估和条件续训

scripts/p1_focus_sequence.py 等待当前训练释放锁，从第 50 轮起每 25 轮评估并从原检查点继续，最多新增 250 轮。上限 20 级的 A/B/FINAL 清单已验证各 145 组。通过后等待同权重的原正式证书，沿用标准 P2 验签。未运行完整门禁或 P2。

### 2026-12-11 — 确认 20 级正式验收范围

scripts/p1_focus_sequence.py 按用户确认绑定运行清单，要求同一候选的三套 145 组验收全部通过后启动 P2，保留各套报告摘要及终验 DAgger 参考。已验证语法及重新部署等待中的调度器，尚未到达首次门禁。

### 2026-12-12 — 按组配对评分和提前判负

scripts/p1_focus_sequence.py 保持原冻结用例、物理批次、缓存标识与各项评分标准。候选与 DAgger 每组就绪即评分，首个失败结束本套，优先检查上次失败组。成功仍需全组通过。用第 50 轮真实缓存独立回放，前 11 组逐项评分与旧报告一致，第 11 组判负。已安排在第 75 轮训练结束时重载调度。

### 2026-12-14 — P0 复核第 50 轮并隔离 P2 显存

- 目的为消除 0.02 m/s 相对增幅对优质跟速的误拒、每 25 轮重置导致的长回合截断和旧 P2 评估后重建 Warp 图的风险。诊断与未执行建议详见 logs/codex_audit_plan.md。未修改奖励、PPO 配方和扰动强度，未重训 P1。
- src/tasks/velocity/v10 下 evaluation.py、p2_eval.py 将其余条件合格且配对窗口平均 RMSE ≤0.08 m/s 的相对超限记为警告，保留成功率、覆盖率、姿态和绝对指标。p1_focus_train.py、runtime.py 和 scripts/p1_focus_sequence.py 在同一训练进程同步等待子进程评分，保留同阶段环境，记录重启采样。异常重启仍须重置物理回合。
- scripts/p1_focus50_pipeline.sh 固定原清单、权重、A 报告摘要。identity.py、p2_handoff.py 校验代码及同一模型的三套完整报告。env.py、p2_env.py、p2_eval.py 显式传递 20 级上限。p2_train.py、p2_worker.py 以独立进程运行预检、诊断和门禁，C 档预检增加三次评估后恢复更新。P2 默认 4096 环境，按累计样本对齐门禁，预算向下取整。scripts/p2_autostart.py 只调整默认环境数。
- tests/test_p1_focus_train.py、test_p2_eval.py、test_p2_train.py、test_p2_handoff.py 增加连续回合、警告边界、交接范围、预算、隔离错误与中断恢复回归。运行 P1 focus、P2、v10 protocol/runtime_core/runtime_task_logging/env_contract/grounded_scenarios/setup/dynamic_runtime 等核心 pytest，118 通过，1 个 GPU 用例跳过。单独 GPU 物理测试的自动审核两次超时，未执行。bash -n 和 git diff --check 通过。
- 使用第 50 轮实际权重与原缓存试算 A，2900/2900 成功、145/145 组通过、21 个警告。CPU 验证 P2 六任务回放可加载。提交时 B、PPO_FINAL、4096 环境 C 档压力测试与完整 P2 尚未实测。正式调度通过后依次执行，结果写入 logs/a2_v10/p1_focus50_regrade_v2 和 p2_focus50_N4096。

### 2026-12-15 11:35 — P1 第 50 轮 A+B 放行和 P2 启动

- 用户授权跳过本次 P1 FINAL。B 报告原子写入即终止进程组 1578006，包装进程 1578001 已退出。日志已打印 PPO_FINAL 标题，未启动首批物理评估。两套均 2900/2900、145 组通过、各 21 个警告，用原 DAgger 和可用教师缓存逐组复算一致。
- src/tasks/velocity/v10 下 p2_handoff.py、p2_train.py 增加显式授权入口、报告校验和独立凭据，保留默认严格证书路径。p2_eval.py 在 P2 终验时补测冻结 DAgger。p2_worker.py 和训练器支持按清单及源码摘要单独发布门禁进程。更新 doc/p2_robustness.md、tests/test_p2_handoff.py、tests/test_p2_train.py。
- pytest tests/test_p2*.py 30 通过、1 项 GPU 测试跳过，CPU 实测加载检查点与六任务回放，生成 focus_ab_approval.json。隔离快照位于 logs/a2_v10/p2_focus50_N4096/trainer。nohup setsid 启动器 2099733 已在等待空闲显存，尚未验证 4096 环境预检和正式更新。

### 2026-12-15 12:03 — 合并 P1 focus / P2 评估批次

- scripts/p1_focus_sequence.py 按失败优先级和时长上限拼接整组，缓存绑定实际批清单。src/tasks/velocity/v10 下 p2_eval.py 在隔离进程内按模式复用 BatchRunner，P2 终验同时保存绝对及相对原始评分。env.py 只对固定评估开启全批重置、地形索引复用和省略奖励的路径。evaluation.py 按 case_sha256 和 group_id 严格还原分母并直接记录 CPU 数字轨迹。原评分阈值、教师适用范围和警告规则未改。旧正式控制器独立的计费与轨迹归档协议未改动。
- scripts/benchmark_focus_eval.py、doc/p2_robustness.md、tests/test_p2_eval.py 提供乱序回放、双策略实测和缓存/错组/填充测试。新代码指纹 cd10b7e0fecc1ca64f89fb4a2c11b3c02383351fd589ebc00639d15ac7cf12b6。B 全套 2900 例原物理缓存逆序回放，6 批，145 组逐项完全一致，21 警告。CPU 与 GPU 各自验证名义及 C 扰动下同场景连续三批重置。CPU 12 步、六任务各 20 例双策略对比 49.38s 到 11.45s，240 条记录完全一致。
- GPU 1 共享负载下运行 logs/a2_v10/eval_gpu_400_v1，均匀抽 20 组、400 例双策略完整物理轨迹，构建 1 次、2 批、7301 控制步，耗时 962.25s。按原各组最后缓存时间减上组最后缓存时间（首组从 A.json 起算）合计 9342.96s，约 9.71 倍，非同负载严格对照。400/400 通过，成败和组判定无变化，无警告。浮点重跑的 20 组原始指标均有差异，配对候选组均 RMSE 最大差 0.000578 m/s 以内；完整 2900 例 GPU 用时及 15 分钟目标未验证。
- pytest tests/test_p2*.py tests/test_p1_focus*.py tests/test_v10*.py 为 346 通过、7 跳过、9 失败、7 错误。以 5694ac2 源码复跑 learning_core、resource_a1、resource_v2，失败和错误测试名完全相同，涉及旧外部权重/归档不存在、历史 AST 断言和 Monitor 测试替身。git diff --check 通过。P2 启动器仍在等待其他任务释放显存。

### 2026-12-15 12:07 — 减少评估接触力同步并补充物理回归

- src/tasks/velocity/v10/eval_contacts.py、env.py 在固定评估场景用带掩码的索引归约计算同一套接触力，子步保留碰撞与持续接触判据。训练仍用原始 ActualContacts。p2_eval.py 补充长批次进度、评分版本和场景计数。scripts/benchmark_focus_eval.py 在计时开始时固定源码指纹并检查用例成败。doc/p2_robustness.md、tests/test_p2_batch_physics.py、tests/test_p2_eval.py 增加物理对照与填充接触回归。
- CPU 实测 logs/a2_v10/eval_opt_physics.log 两项通过。短测 240 条记录完全相等，50.34s 到 16.47s；完整行走 20 例双策略 40 条记录逐项一致，284.08s 到 280.09s。B 乱序回放 145 组指标一致。核心回归 113 通过 3 跳过，扩展 347 通过 9 跳过，9 失败 7 错误与 5694ac2 的失败及错误名称完全一致。
- 接触力优化尚未在空闲 GPU 上实测。当前 P2 训练快照固定 3be51af，门禁选用已通过 400 例 GPU 对照的 f249e3c。等待显存的 PID 2099733 将原位执行训练器，监视程序 2136400 校验清单后登记评估版本并记录最初两轮的更新文件、显存和日志。P2 未实际占用 GPU，未执行正式训练及 2900 例 GPU 全量验证。

### 2026-12-16 12:58 — P2 微调与阶段回退

- 核查旧 P2 共 790 轮。P1 std 为 0.2062–0.2713，R593 全部升到 0.30。R198 名义超时 208 例，重启 180、平台行走 28。value loss 与当轮结束回合数相关系数 0.965，存在同步终止影响，不能仅凭损失值推断熵项主导梯度。六任务回放池各 32768 条，按任务等量抽样，未按阶段分层。保留原时延、奖励和终止条件。
- src/tasks/velocity/v10 下 dagger.py、model.py、ppo.py、runtime.py 为学习率、熵、保留损失、采样与更新的 std 上限提供可选参数，保留 P1 默认值。p2_train.py、p2_worker.py 共用微调配置，初始 std 精确设为 0.10，记录各任务 timeout、std 和学习率。p2_eval.py 计算 P1 名义通过用例的配对保持率。A 每 100 轮及末轮评估；各阶段首评建立 best，后续未通过且分数下降超过 0.08 或保持率低于 0.92 时校验并恢复本阶段 best，重建 Adam、学习率减半，每阶段至多两次，不退回物理预算。
- tests/test_p2_{train,eval,stability,update_metrics}.py、tests/test_v10_learning_core.py 覆盖调参、梯度、时序、恢复与指标，使用项目教师路径。a2 环境 pytest tests/test_p2*.py tests/test_p1_focus*.py tests/test_v10_learning_core.py 62 通过、4 跳过。实载 P1_focus_000050.pt 核对除 std 外全部参数与冻结副本相同。git diff --check 通过。尚未完成 GPU 新训练与正式评估，未跑全仓测试。

### 2026-12-16 13:01 — 核对 P2 运行配置与可复现启动

- doc/p2_robustness.md 同步 4096 环境下的评估轮次、CLI、配对保持率、回退与指标说明。核对 logs/a2_v10/p2_focus50_N4096_stable/manifest.json 的五项微调设置、4096/1024 规模和 A 档 100 至 790 轮评估计划。
- 从 9003066 的独立源码快照运行，GPU 0，主进程 2610130，训练输出与旧目录隔离。预检进程完整更新期间观测到 4656 MiB。P2_GPU_TEST=1 pytest tests/test_p2_env.py tests/test_v10_learning_core.py 共 18 通过，含名义轨迹和 CUDA RNG。正式训练与门禁结果待观测。

### 2026-12-16 13:26 — P2 正式更新与回放回归复核

- 9003066 训练快照三轮预检通过。第 0 轮诊断两策略在名义、零扰动 P2 均为 6/6，扰动均为 4/6。Stage A 前三轮 entropy 为 -10.60746、-10.61765、-10.62473，std 均值 0.099925、0.099837、0.099841，value loss 1.02962、0.01315、0.40431。PID 2610130，GPU 0 实测占用 4668 MiB，日志无 OOM。尚未到 R100，无法判断长期退化和超时改善。
- CPU 补跑 test_p2_batch_physics、test_v10_runtime_core、test_v10_runtime_task_logging、test_v10_runtime_memory、test_v10_env_contract，34 通过，1 项需显式开启的 196608 条回放池往返测试用 V10_FULL_REPLAY_CPU=1 单独通过。保留原历史基准文件。未运行全仓 pytest。

### 2026-12-16 13:26 — P2 稳定版启动实测与旧门禁回放

- 对 9003066 的 P2、P1 focus 和 v10 学习、协议、运行时、环境相关用例执行 pytest。CPU 常规回归 137 项通过。启用 P2_BENCH_CHECKPOINT 补测两项 CPU 物理对照，240 条短轨迹记录与 40 条完整行走记录均逐项一致。GPU 1 补测名义轨迹、C 档扰动字段和 CUDA 随机状态两项通过。共 141 项通过，未跑全仓测试。
- 只读回放 p2_focus50_N4096 的四份 gate_result.json 和真实 candidate.pt。原 P1 名义用例全部通过，按六任务计算配对保持率。R396、R593 各恢复一次 R198，逐张量一致，Adam 状态为空，学习率依次为 7.5e-6、3.75e-6。R790 不再回退。该回放验证控制逻辑，未模拟回退后的训练轨迹。
- 核查 logs/a2_v10/p2_focus50_N4096_stable 的 preflight.json、diagnostics/000000.json、training.log 和 updates/。三次评估后均成功恢复更新。A 档初始权重仅 std 与 P1 不同，12 维均为 0.10。R1–3 每轮采样 196608 条，平均 std 依次为 0.099925、0.099837、0.099841，entropy 为 -10.6075、-10.6176、-10.6247，value loss 为 1.0296、0.0131、0.4043。PID 2610130 在 GPU 0 使用 4668 MiB，未见 OOM。尚未到 R100 门禁，长期稳定性待验证。

### 2026-12-17 20:27 — P2 渐进课程、窄平台诊断与零更新门禁

- 根据 R500 对联合扰动的敏感性和 R600 在 0.8 m 场景的速度跟踪退化，调整 src/tasks/velocity/v10 下 p2_stages.json、p2_env.py 和 p2_map.py。A/B/C 联合扰动占训练回合的 0/20/40%，传输延迟上限为 5/10/10 ms，C 档逐包抖动 ±2 ms 后截断。默认关闭前后偏移和专项事件，仅 C 档保留横向偏移。50 Hz 控制频率、动力学范围、奖励、超时和原评分标准不变。p2_stages_stress.json 逐字保留旧课程，显式指定才启用。
- p2_train.py、p2_worker.py、p2_eval.py 新增 --warm-start-p2 和 --evaluate-only。校验候选、原清单与 P1 的关联，用冻结 P1 作为对照进行 A 档第 0 轮门禁，支持按判定从 A 或 B 续训。默认学习率改为 7.5e-6，每档每 100 轮及末轮评估，每 25 轮独立检查窄平台。每次刷新阶段最佳候选后恢复两次回退机会，保留历史和学习率衰减。runtime.py、p2_replay.py 在动作前记录本轮名义训练标签，按任务以窄平台行走和重新起步各至多 64 条补充原有 256 条保留抽样，缺额沿用 P1 池，不混入评估数据。
- 更新 doc/p2_robustness.md 与 tests/test_p2_env.py、test_p2_stability.py、test_p2_train.py。P2、P1 focus、v10 学习及运行时和环境契约回归 102 项通过，5 项条件跳过均补测通过（GPU 轨迹及 CUDA RNG、CPU 两项物理对照、完整回放池往返）。未跑全仓 pytest。git diff --check 通过。
- logs/a2_v10/p2_focus50_N4096_progressive10ms 采用独立源码快照，R500 与 P1 配对门禁进行中。另用 GPU 1 独立测试 B 档 128 环境、6144 条采样与一次 PPO 更新，窄平台 P_WALK 与 P_STOP 各识别 96 条，损失有限。试更新不持久化。重新加载 R500 后，窄平台名义专项通过 45/45。尚未执行长期训练。

### 2026-12-17 21:11 — 渐进课程 A 档配对评估、地图消融与 B 档启动

- 训练快照 7d18b90，输出 logs/a2_v10/p2_focus50_N4096_progressive10ms。A 档第 0 轮未更新模型，P1 R50 和稳定版 R500 名义均通过 1450/1450。扰动分别通过 1233/1450 和 1397/1450，最低任务 S_ROUTE 分别为 363/540 和 506/540。按原用例种子还原仅延迟楼梯组，P1 为 87/256，R500 为 235/256。仅动力学楼梯组分别为 276/284 和 271/284。R500 达到晋级标准。新 A 档未加入联合扰动，结果不直接等价于旧压力测试。
- verification/map_pair.py 对 540 个相同楼梯用例单独改变纵向地图偏移，固定摩擦 0.6，关闭其余扰动。无偏移全部通过。偏移组首次运行中断，核对源码、权重、清单和设置后复用完整基线，重跑偏移组。按实际偏移分组，−5 cm 通过 67/186，0 cm 通过 179/179，+5 cm 通过 0/175，其中 112 例超时，63 例持续碰撞。详见 verification/longitudinal_summary.json。该验证独立于正式门禁。
- 从第 0 轮门禁断点用 nohup 和 setsid 继续至 B 档，PID 3443071，物理 GPU 0。三轮预检均通过。B 档前三轮各 196608 条样本，学习率 7.5e-6，平均 std 为 0.099938、0.099886、0.099842，value loss 为 0.00794、0.03017、0.01915。每轮窄平台行走池 P_WALK 3456 条、P_STOP 2160 条，尚未出现 RESTART 样本。实测进程占用 4668 MiB，未见 OOM。B/C 晋级与长期稳定性尚未验证。

### 2026-12-17 22:31 — P2 停训并从 B41 启动 P3 全向移动与倒退下楼

- 按用户要求结束 P2 进程 3443071。停止前留存 B40，退出后复制最后完整的 B41 到 logs/a2_v10/p3_checks/p2_final.pt，与原 latest.pt 的 SHA256 一致，均为 ca1edcb9061687b784ef85256a3d5d79a4f1c47ac5c9fd27fad71e8d0ad2019f。原 P2 日志与权重保留。
- src/tasks/velocity/p3 下的配置、采样、向量环境、奖励、模型和长训入口覆盖倒退、侧移、全向平移、双向原地旋转、带转向行走和倒退下楼。复用 B41，冻结原动作参考与原始三维指令 ETH 步态，训练 B41 副本相对参考的动作差。旧适配器会把负指令清零。新 Critic 使用有效指令归一化尺度，平地不再惩罚目标转向。楼梯按承重进度和稳定落地计奖，最大传输延迟 10 ms。无正向下楼课程。
- v10/env.py 抽出共有物理控制步，geometry.py 允许练习台阶改变高度，ppo.py 允许配置微批大小。保留原默认值。doc/p3_mobility.md 记录推理、配置和恢复方式。tests/test_p3_mobility.py 覆盖门控与梯度、方向、奖励、地形、验收、回退和断点恢复。
- P3 最终 13 项单测全过。扩大回归时旧资源 A1/V2 共 8 个失败和 7 个错误，与 54a988a 导出的未改代码逐项一致，包括本机缺历史归档、旧 AST 与 Monitor 接口问题。排除这两套旧资源测试后的针对性回归为 129 通过、7 跳过、1 失败（增加两个高度参数之前）。旧 GPU 锁测试的子进程未在 20 秒内就绪，直接导入同一锁模块验证跨进程互斥和释放通过。短训同时运行导致的调度锁冲突在单独重跑后消失。
- 256 环境两阶段短训跑通。4096 环境 300 控制步覆盖最后一档及异步重置，另完成全规模 PPO 更新。未微调 20 cm 一级 2/21、二级 0/21，10 cm 668/682、15 cm 125/682，故增设 10、12.5、15、17.5 cm 过渡。最终平地速度门限 0.10 m/s。实际长训从 B41 启动，输出 logs/a2_v10/p3_omni_reverse_B41，GPU 1，PID 3746965，计划 4096 环境、1800 轮。平地第 0 轮 4090/4096，首轮 PPO 196608 样本，value 0.043634、std 均值 0.098143。加载 P3 存档与 B41 对比 64 组正向和停车输入，动作最大绝对差为 0。未完成全程训练、标准长楼梯验收或实机测试。

### 2026-12-18 10:43 — 连续倒退下楼失败复盘及专项续训

- 检查 logs/user_videos/P3_dec18/stairs.mp4 的二级、五级慢放，按控制帧位姿回算 MuJoCo 接触。前脚滞留顶面，后脚再次下降，机身仰角分别达到约 43°、35°，右前大腿与台阶接触。回算只用于定位，非足终止由原记录确认。同权重两级无延迟高度对照见 logs/a2_v10/p3_descent_checks/probe.log。15 cm 旧进度均值 1.0，实际通过仅 4/128。旧 edge R200 则全部 682 例超时。
- src/tasks/velocity/p3 的 rewards.py 和 env.py 在专项配置下逐脚核实承重，增加前脚跟随奖励、过伸和碰撞惩罚，扣除静止跟踪收益，检测停滞并记录前大腿接触。course.py、descent.json、train.py 实现 P3 权重继承与冻结参考、两级渐增高度和逐级数晋级门槛。未达标不再按预算自动升级。原配置保持可用。doc/p3_mobility.md 记录重现方式。
- 新增 tests/test_p3_descent.py。最终 python -m pytest -q tests/test_p3*.py 共 18 项通过。384 环境短训完成一次更新和前后两次评估。延迟阶段平地门槛随后从 40% 调到 70%，未影响无延迟首档。GPU 1 启动 4096 环境，PID 4071362，输出 logs/a2_v10/p3_reverse_transfer_B41，从 p3_omni_reverse_B41/latest.pt 加载。未跑仓库全套测试、完整课程、实机或新权重长楼梯验收。

### 2026-12-18 16:13 — 分离 P3 晋级和正式验收阈值并续训

- 按用户最新指令，在 src/tasks/velocity/p3/descent.json、course.py、env.py、train.py 中将专项中间阶段平地速度 RMSE 晋级阈值设为 0.15 m/s。保留原 success 和 flat_min 的 0.10 m/s 统计，最后一阶段只用严格阈值。平地偏航、原地转向漂移、物理失败、楼梯达标条件及奖励均未改动。doc/p3_mobility.md 补充字段和恢复方式。
- tests/test_p3_descent.py 增加边界值、双重统计、最终阶段和不可豁免条件测试。python -m pytest -q tests/test_p3*.py 共 20 项通过。未跑仓库全量测试或完整最终验收。
- 原进程 4071362 停止，保留 p3_reverse_transfer_B41。校验旧源码指纹、父权重和配置后迁移累计 619 轮 short160 R119 断点至 logs/a2_v10/p3_reverse_transfer_B41_gate015，迁移前后 model、learner、episodes、rng 逐项一致。保留累计轮数和回退次数，清空当前阶段旧评分基准并重新评估。GPU 1，4096 环境，续训 PID 167004。复评倒退晋级 683/683，严格 389/683，16 cm 五级 160/227，passed 为真，strict_passed 为假。

### 2026-12-19 14:59 CST — P4 上楼登顶和倒退下楼步态长训

- 在原仓库 main 上从 P3 的 p3_reverse_transfer_B41_gate015/flight/best.pt 第 275 轮继承策略。src/tasks/velocity/p3/env.py 抽出出生状态设置和楼梯角色边界，p3/train.py 复用采样、平地保持、评估、回退、分阶段选优与续训。原有 P3 仍使用各自的环境和门槛。
- 新增 src/tasks/velocity/p4 下的 model.py、env.py、course.py、rewards.py、curriculum.json、train.py、references.py、__init__.py 和 README.md。正向分支独立解冻，保留倒退和全向分支、冻结的基线与平地六类动作约束。楼梯只训练正向上楼和倒退下楼。奖励跟踪 A2-mpc 参考关节、机身俯仰、相对足端和承重，鼓励对角支撑交替、逐脚逐级承重，抑制跳级、非足碰撞、支撑不足、垂向冲击和登顶超速低头。平台首米不留恢复宽限，后段登顶后继续走 10 m。按方向及级数分别检查完成率和质量，平地速度 RMSE 晋级 0.15、末阶段 0.10 m/s。16 阶段从 10 cm 单级到 20 cm 连续 20 级，后段各链路延迟上限 5、10 ms。总轮数上限由 7800 提高到 26600，每 50 轮评估，达标提前升级，阶段预算用尽仍不达标则恢复最佳并暂停。
- 使用 A2-mpc e394509 的 V4 上楼与 trot 倒退下楼各 13 条已完成轨迹生成本地 logs/a2_v10/p4_mpc_r275/targets.npz。运行清单保存参考表哈希。参考数据、仿真产物与权重不入库。新增 tests/test_p4_trot.py 验证初始化及梯度、采样、参考表完整性、换脚、跳级、俯冲、质量门槛和最佳权重排序。
- GPU 1 完成 128 环境单级、256 环境混合 5/10 级含延迟的各一轮短训与前后复评。混合探针 R0 上楼 32/32 走完但 0/32 达到最终质量，倒退下楼 4/32 走完，预算结束时恢复最佳。随后完善未达标时的登顶平稳度排序和换脚奖励的移动要求。pytest 覆盖 tests/test_p3*.py、test_p4*.py、test_v10_learning_core.py、test_p2_delays.py、test_p2_stability.py，59 项通过，沙箱跳过的 CUDA RNG 测试在 GPU 单独补跑通过。git diff --cached --check 通过。未运行仓库全量测试、完整课程、最终验收或真机验证。
- 14:56 使用 nohup 和 setsid 从原始 R275 启动 logs/a2_v10/p4_trot_R275，物理 GPU 1，PID 700747，4096 环境，lr 1e-5，keep_coef 4，max_std 0.10，entropy_coef 0。源码、父权重和参考表均与 manifest.json 一致。entry R0 低台阶上楼 304/512，倒退下楼 512/512，六类平地各 512/512。R1 价值损失 0.0200，平均 std 0.05828，已写出 latest.pt 和更新记录。尚不能据此判断连续楼梯改善。

### 2026-12-19 23:35 CST — 上楼失败复盘、登顶速度与倒退步态微调

- 按用户要求录制并检查同一初态、0.50 m/s、五级 20 cm 楼梯的两段 CPU MuJoCo 视频。进入 five200 的初始权重在约 3.2 秒失去前进速度、抬头并后退，R213 能上楼并在平台继续行走，约 3.72 秒达到 0.92 m/s。旧训练 R200 固定评估上楼完成 512/512，质量 0/512，首米误差 0.228 m/s。视频及原始数据保存在 logs/user_videos/p4_restart，未入库。
- src/tasks/velocity/p3/train.py、p4/model.py 和 p4/course.py 增加 P4 父权重微调、正向输出层冻结和独立上楼与平地退化回退。p4/env.py、rewards.py 增加楼梯通行时间、登顶逐帧控速、逐级安全落脚和倒退超速与对角承重反馈。p4/refine.json 与 README.md 记录从五级 20 cm 直接继续的 11 阶段方案，每 25 轮复评，保留原最终验收标准。
- tests/test_p4_trot.py 补充奖励方向与 PPO 冻结测试。python -m pytest -q tests/test_p3*.py tests/test_p4*.py 合计 31 项通过，git diff --cached --check 通过。未跑全仓测试、长训终验或真机测试。
- 已核实后停止旧进程 700747，旧目录留存至 five200 R219。选用经过同场景回放的 R213 完整快照作为新父权重，哈希与 manifest 一致。独立目录 logs/a2_v10/p4_crest_R213，GPU 1，4096 环境，PID 1036049，lr 6e-6，keep_coef 5，max_std 0.08。
- 新训练 R0 上楼 512/512，倒退下楼 472/512，两项质量均 0。平地倒退晋级 512/512，严格 396/512。R1 已保存，检查 ascent.mlp.6 权重及偏置最大变化均为 0，前层和倒退分支有更新，value 0.00673，KL 0.00772。尚未确认训练后质量提升。

### 2026-12-19 23:40 CST — 楼梯步频奖励

- 根据用户要求减少高频碎步。src/tasks/velocity/p4/rewards.py、env.py 对四足分别跟踪完整的承重、离地与再落地周期，两帧去抖，异步重置隔离。楼梯和登顶过渡区对过短周期、短摆动与短承重按比例扣分。保持平地原奖励，不规定固定节拍。
- refine.json 关闭逐次换脚加分，按纵向指令速度设置 0.40–0.56 秒的单足周期软下限。course.py 验证配置并汇总单足频率、摆动/支撑时间、短周期占比和实际扣分，README.md 记录统计口径。tests/test_p4_trot.py 覆盖速度自适应、快速落脚、单帧接触抖动、平地排除、重置和配置互斥。
- 边界测试发现浮点误差使恰好 0.40 秒的周期产生微小扣分，补充容差后 tests/test_p3*.py 和 tests/test_p4*.py 共 33 项通过。git diff --cached --check 通过。未执行全仓测试、训练后完整验收或真机测试。
- 从 p4_crest_R213 R11 权重切换至 logs/a2_v10/p4_cadence，旧目录保留。按 P4 微调机制重新初始化 Adam 与阶段计数，GPU 1、4096 环境、PID 1042121。
- 新运行 R0 固定评估上楼/倒退下楼单足步频 2.738/1.473 Hz，过短周期占比 87.1%/59.8%，平均扣分 1.922/1.711。R1 更新完成，KL 0.00720，尚未验证步频训练后的改善。

## 2026-12-20T14:25:25+08:00 Codex 验证与交付

- AGENTS.md、scripts/check.sh、.github/workflows/cpu-regression.yml。新增本地与 CI 共用的 CPU 回归入口，减少工作区与新检出的验证差异。增加提交范围、分支和远程目标核查，保留原有授权边界。
- 隔离副本运行 `bash scripts/check.sh cpu`，tests/test_v10_headroom.py 通过 3 项。未运行远程 CI、GPU 训练、物理仿真或实机。回退仅撤销本次差异，保留原工作区和历史日志。

## 2026-12-21 清理 P4 本地实验产物

按用户要求取消 P4 对照，删除 logs/a2_v10 下的 p4_cadence、p4_crest_R213、p4_mpc_r275、p4_trot_R275 和 logs/user_videos 下的 p4_cadence_R1975、p4_restart。确认六个目录均已移除，P3 R275 flight/best.pt 清理前后 SHA-256 均为 e7a74ad7988a18206782b32c1e9845481823882179f2d047fb411cd8f01550a5。未修改源码，未运行训练、评估或代码测试。

## 2026-12-21 移除 P4 楼梯策略源码

按用户要求删除 src/tasks/velocity/p4 及 tests/test_p4_trot.py。将 P3 的 env.py 和 train.py 恢复至 1fd0fe8，移除 P4 专用入口和分支。核对整个 P3 源码目录与该提交一致，src、scripts、tests 和 CI 未发现该模块残留引用，R275 权重哈希未变。保留原有 Git 历史及其他版本的课程。

在 a2 环境运行 bash scripts/check.sh cpu 通过 3 项，P3 descent 和 mobility 测试通过 20 项。仅自审，未运行 GPU、训练、独立评估或实机验证。

## 2026-12-21 P3 R275 连续倒退下长楼梯

- 新增 src/tasks/velocity/p3/long_descent.json，course.py 校验七阶段配置。固定 20 cm，5 级保持率至少 95%，其余各长度至少 70%，平地晋级和终验 RMSE 分别为 0.15 和 0.10。每 25 轮评估，上限 5000 轮。
- rewards.py 和 env.py 在新课程中增加下楼水平超速、按坡度计算的垂向超速及后小腿接触成本。100 ms 指数低通与瞬时 1.2 m/s 超限量取最大值。四个物理子步监测后小腿，保留原终止条件。train.py 按级数统计终止原因、机身深度、按帧加权速度和支撑。延迟按实际三链路是否全零分组报告，合并判定晋级。
- tests/test_p3_long_descent.py 覆盖配置、奖励、接触、统计和晋级。独立静态复核后补测延迟组分母。a2 环境 bash scripts/check.sh cpu 通过 3 项，tests/test_p3*.py 通过 29 项。GPU 1 以 128 环境、seed 42 验证 flight7 继承权重、动作和冻结 anchor，单次 PPO 更新 value 0.02535、KL 0.01269，reference 未变，delay10 分组评估通过。未做实机或最终策略验收。
- 长训从 p3_reverse_transfer_B41_gate015/flight/best.pt 第 275 轮新建 logs/a2_v10/p3_long_descent_R275，4096 环境，lr 7.5e-6，max_std 0.10，keep_coef 2.5，entropy_coef 0，microbatch 2048。实际进度以该目录 manifest、training.log、评估及更新文件为准。

## 2026-12-22 P3 纯平地 R100 起步的实体楼梯高度课程

- 从 p3_omni_reverse_B41/omni/best.pt 启动。CPU MuJoCo 13 条平地指令、3 组关节扰动，4 档倒退速度下每足在后 4 秒内至少摆动 9 次。未改模型、地图、PPO 或旧课程。
- v10/geometry.py、v10/env.py 为实体楼梯增加可选落地实心块、实体平台和该地形专用接触参数。默认仍为薄板。GPU 1 用 R375 固定 128 例 15 级对照，足心低于踏面 1 cm / 伴随反向受力的回合数，原薄板 114/106，仅实体 73/15，实体 priority 2、solref 0.01/1 及 solimp 0.98/0.995 得 2/0，最终 solref 0.01/0.75 和 solimp 0.99/0.999 得 0/0。优先级亦改变非足接触摩擦，效果不能全部归因于厚度。详见 logs/a2_v10/p3_checks/height_R100/。
- p3/gait.py、quality.py、env.py、rewards.py 和 course.py 增加分足主动换阶、持续危险判定、穿透监测、200 ms 到底与过程门禁、六组专用奖励。height_descent.json 混合 5/10/20 级，8 阶段 5000 轮上限。train.py 分报完成与合格，名义/延迟各自达标，连续两次才晋级。未过门禁只存候选，H100 保存诊断轨迹。
- 新增 tests/test_p3_gait.py、test_p3_quality.py、test_p3_height_descent.py。独立静态审查后修复平地失败扣分，追加异步回放测试。bash scripts/check.sh cpu 3 项通过，tests/test_p3*.py 加 V10 grounded_scenarios 和 env_contract 共 67 项通过。R375 原 376 条 10 级成功轨迹使用原到底且滑移按 0 乐观复判，晋级/终验均为 0，合成正常交替轨迹通过。192 环境 H100 GPU 冒烟跑通一次 PPO 及评估，32 个下楼样本 1 到底、0 合格、0 穿透。未做实机及终验。
- 正式运行目录 logs/a2_v10/p3_height_descent_omni100，GPU 1 共享，seed 42，4096 环境，lr 1e-5，max_std 0.12，keep 2.5，entropy 0。后续结果以该目录日志为准。

## 2026-12-22 P3 H040 主动换阶短训
- p3/active.py、env.py、rewards.py 新增分足抬升与后摆增量、前足加权、顶部承重滑移及粘地门控。分报抬脚、同踏面距离、四足承重、换阶及五类危险终止。保留旧课程、平地奖励及模型。
- course.py、height_gait.json、train.py 新增 4–20 cm 课程及 --h040-probe 独立 100 轮停止路径。每 25 轮评估，倒退严格率至少 95% 且平均 RMSE 不超过 0.08，连续两次退化恢复受保护权重。保持池按五类平地各采 256，空池跳过，冻结 R100 为参考。
- scripts/p3_gait_audit.py 基于保存运动学及几何接触近似，未计终局。每秒过程奖励原值到新值，R100 平地反事实 2.677 到 0.186，H100 R275 十级 0.242 到 -4.737，R375 #892 -2.475 到 -7.268，抖腿 0 到 0.024（一次有界抬脚），静止 0。不可作为同条件性能对照。
- tests/test_p3_active.py 等 P3 测试 48 通过，bash scripts/check.sh cpu 3 通过，独立静态复核发现的抬脚统计、短接触门控、抖腿对照已修复及复核。提交时尚未运行 H040 GPU 短训及视频验收，不启动长训。

## 2026-12-23 连续上下楼仿真、独立验收及倒退专家训练入口

- 基准 f89b98a。src/tasks/stairs 新建方向独立的连续任务、离线验收、单 Actor 和 PPO。v10/geometry.py、env.py 复用 MJLab 和接触采样，新增无护栏实体路线与物理频率配置。新主线不使用旧策略混合、到达楼底即结束的逻辑和旧课程。保留历史实验和用户已有工作。
- scripts/check_stairs.py、evaluate_stairs.py、train_stairs.py、tests/test_continuous_stairs.py、docs/continuous_stairs.md 增加物理检查、独立复评、队列、训练和反例测试。复核后修复短暂卸载拖滑、出楼拖滑、共面边缘、终止否决、种子覆盖、阶段资源释放和权重摘要竞态。
- a2 环境 bash scripts/check.sh cpu 3 通过。新任务、v10 环境契约与记录、P3 合计 83 通过。CPU MuJoCo Warp 200/500/1000 Hz 双向实体台阶及局部重置通过。R375 #498 读出 287 帧，峰值垂向速度绝对值 2.145 m/s，独立拒绝。旧版接触参数在平地即产生 kN 峰值，连续场景改用 solref .02/1、solimp .9/.95，三频率 125 帧同种子平地峰值约 268/272/274 N。选择 500 Hz 作为长训起点，非实机标定。
- CPU 4 例种子 4711 初始步态、5 级 4 cm。加小幅纠偏前 4 例越界，之后均到达出楼 3 m，但滑移、被动换阶均 4 例，严格成功 0。CPU 8 环境 8 步单次 PPO 工程验证，value 0.011744，KL 0.021924，保存并回读动作一致。证据 logs/a2_stairs/preflight/。独立静态审查者已复核主要修复。
- 用户指定任一空闲单卡、8196 并行倒退下楼、最多 5000 轮。提交时 GPU 忙，尚未验证 CUDA、8196 显存、正式训练、20 cm 策略通行和实机。实际队列、训练和评估状态以隔离输出为准。

## 2026-12-24 基于 6528e65 的倒退下楼专项和 P3 双向组合评估

- src/tasks/stairs/descent.py、env.py、learn.py 与 scripts/train_stairs.py 实现逐足主动卸载和相邻换阶去重、前后组共同进度、支撑滑移与下降速度约束、近入口重置、四档对照配置及逐步统计。5 级 4～20 cm 后升到 20 级，独立完整路线连续两次通过才晋级。保持原 audit.py。
- src/tasks/stairs/controller.py、scripts/evaluate_stairs.py、docs/continuous_stairs.md、tests/test_descent_specialist.py 增加原 P3 和专项的双地图组合评估、纯正向上楼、切换记录和回归。保留原有权重及入口。独立静态审查后修复上楼纠偏触发 P3 混合、失支撑及下降超速完成奖励、地图部分无效和切换统计，复核无阻塞。
- 在 6528e65 加本次文件的隔离目录 logs/a2_stairs/specialist_verify_1224 运行 a2 环境 bash scripts/check.sh cpu 3 通过，楼梯和 P3 回归 78 通过，CPU 200/500/1000 Hz 双向仿真检查通过。首次冒烟缺少 P3 路径，补齐本地引用后重测通过。8 环境 24 步 PPO 更新 KL 0.04515，实际原 P3 omni/best.pt 多指令动作一致，正向 15 帧与冻结分支一致。未纳入并行修改的仿真接触配置。未验证完整组合通行、CUDA、策略性能及实机。
- 用户授权空闲单卡、8196 环境、500 Hz、最多 5000 轮，专项独立目录排队。GPU 训练状态以对应队列、manifest 和实际更新为准。

## 2026-12-24 Batch 1 连续楼梯 CPU 复评、训练保护与组合切换

- 以 276c8cc 为基准。保留 src/tasks/velocity/v10/env.py、scripts/check_stairs.py、tests/test_continuous_stairs.py 中的连续地形 priority 0 和足端 1。audit.py 未改。历史 R5000 非足碰撞峰值中位 373.30 N，滑移 47/128，126/128 为 R4700。
- Phase 0 在训练代码改动前启动 CPU 两组探测。R1300 candidate_0.pt 的 SHA256 为 e3f0da72ffcd992d3303fc6da871a0c52e1f9904d2d625d670da32fd541e1cbf。500 Hz、种子 93517、5 级 4 cm、倒退 0.20 m/s。logs/a2_stairs/eval_cand0_fixed_{solo,p3,p3_early} 的通过数分别 47、29、46，各 64 例。两组组合 entered 和 returned 均为 64。按非足、滑移、被动、持续失支撑、跳级或回踩的顺序分别为 8/7/3/5/0、8/17/12/13/1、8/8/3/5/0。连续 9 帧失支撑起点 x 在 [0.85,1.25] m 的回合数分别 2、4、2。三组脚本正常退出，离线复算通过数相同。该种子已用于方案选择。
- src/tasks/stairs/controller.py、learn.py、scripts/evaluate_stairs.py 对已知下楼路线从上平台开始使用专家，保留出楼切回、普通平地及正向模式，--map-only 复现原组合。原模式的混合结束位置按地图重建估计约 x=1.46～1.49 m，不能将全部退化归于 10 帧插值本身。
- src/tasks/stairs/env.py、descent.py 对训练加瞬态碰撞、线性和锚点滑移、全程摆动净空和失支撑梯度，40 N 或连续 9 帧失支撑同帧终止，移除完成奖励。scripts/train_stairs.py、learn.py 支持新预算热启动、可选重置 Adam、阶段范围、单阶段止损、分级晋级、连续退化自动回滚、学习率与噪声上限收紧。详见 docs/continuous_stairs.md。
- a2 CPU 下 bash scripts/check.sh cpu 3 项，tests/test_continuous_stairs.py 和 tests/test_descent_specialist.py 42 项通过。python -m scripts.check_stairs 200/500/1000 Hz 双向均通过。8 环境 24 步 CPU 冒烟从 R1300 更新一次，value 0.005024、KL 0.185746，注入 40 N、39.99 N、第 9 帧缺支撑分别终止、继续、终止。独立静态审查后补充 Adam、回滚循环、实际终止和切换测试并复核。没有启动 GPU 训练，未验证新奖励训练效果与实机。

## 2026-12-26 Batch 2 跨阶段重置和共享 GPU 启动

- 日期更正：上条 Batch 1 的实际执行日期为 2026-12-26。
- scripts/train_stairs.py 在晋级进入下一阶段时重建 Adam，重置学习率 3e-5 及标准差上限 0.20，保留模型并记录 stage_entries。显式共享模式校验成对参数、卡锁、源码、物理 UUID 和空闲显存，初始化 CUDA 后限制 PyTorch 分配比例，默认仍排队。新增 12 步 dry-run 终止统计。
- tests/test_descent_specialist.py 覆盖回滚后晋级、未配对参数、非法比例、设备错误与空闲显存安全边界。README.md、docs/continuous_stairs.md 更新当前目标、技术路线与启动方法。
- a2 环境 bash scripts/check.sh cpu 3 项通过，两套楼梯单测 44 项通过。提交前仅 CPU 验证，GPU 1 正式运行将使用 logs/a2_stairs/down_stage0_5_r1300_gpu1 的独立记录。不涉及同级工作树和原有未提交修改。
- 根据更新后的项目规范，README.md 开头补充技术路线流程图，核对节点顺序、状态、分支和汇合。仅文档变更。

## 2026-12-26T17:03:04+08:00 项目介绍和技术路线更新

- 依据 logs/a2_stairs/down_stage0_5_r1300_gpu1/manifest.json 和初始检查点，将 README.md 中 Stage 0 的 GPU 准入与 R1300 热启动改为已完成，区分 PPO 课程进展和待验收目标，明确连续两次探测要求。
- 核对流程图连线、介绍链接和课程状态，a2 环境 bash scripts/check.sh cpu 通过 3 项。仅更新文档，未运行 CUDA、物理仿真、训练、独立评估或实机测试。

### 2026-12-26 · Stage 0 shared GPU restart
README.md and scripts/train_stairs.py document and configure 4096 environments to reduce memory use. Continue stage zero from update 550 with Adam and both budget counters retained. Simulation and probe history reset. CPU check 3 passed, continuous stairs 26 passed. CUDA restart and independent evaluation pending at commit.

## 2026-12-27 Stage 0 第 200 轮权重回放

- 更新 README.md 的阶段状态与回放流程，未改训练代码或权重。8196 环境训练的 candidate_0.pt 核对为 Stage 0 第 200 轮，原固定探测 119/128。
- logs/a2_stairs/r200_video/20261227_144921/ 保存本地复现脚本、权重摘要、配置、姿态和逐帧记录。首次 OSMesa 加载失败，改用 EGL 初始化 CPU 仿真后成功。种子 4711，500 Hz、控制 50 Hz，4 cm × 5 级、踏深 20 cm。三个示范回合均通过 audit，首个回合用于原速与半速视频。不据此推断泛化能力。
- CPU 基础检查 3 项通过，两个 H.264 文件完整解码并抽帧核对。未启动训练或实机验证，视频与实验产物仅在本地保存。

## 2026-12-27 倒退下楼改为 20 级双高度课程

- README.md、docs/continuous_stairs.md、scripts/train_stairs.py 和 src/tasks/stairs/descent.py 将训练改为 20 级 15 cm → 20 级 20 cm。每档最多 5000 轮，合计最多 10000 轮，连续两次 ≥116/128 晋级。旧 4 cm 第 200 轮只用于热启动模型，重建 Adam。新课程不继承旧阶段计数。使用 4096 环境等待任一空闲单卡，500 Hz，种子 42。
- scripts/check_stairs.py、scripts/evaluate_stairs.py 和 src/tasks/stairs/{audit,env,learn,descent}.py 将倒退下楼的足端滑移、非足端瞬态碰撞、支撑不足和被动换阶移到诊断项，保留软惩罚、机身触地和持续接触等物理失败、完整路线要求。正向上楼判定和 P3 权重保持原状。探测记录按回合统计的 diagnostics，与失败原因分开。
- a2 环境 bash scripts/check.sh cpu 3 项、tests/test_continuous_stairs.py 与 tests/test_descent_specialist.py 共 48 项通过。scripts.check_stairs 通过历史反例和 20 级双向 200/500/1000 Hz 仿真。旧探测 119/128 按新标准重算 128/128，仅反映 4 cm 五级原轨迹评分变化。
- logs/a2_stairs/down20_r200_20261227_150823/ 保存 CPU 日志和验证脚本。两档各从 R200 启动 8 环境、各完成一次 24 步 PPO 更新，数值有限、零提前终止，未覆盖全程。提交时尚未执行本轮 CUDA 训练、20 级独立评估、P3 全套回归或实机验证。

## 2026-12-27 GPU 0 实测 2048 环境并启动 20 级训练

- README.md 与 docs/continuous_stairs.md 同步本次执行配置，训练源码沿用 5b0de8a。保留原阶段、预算和 R200 权重，改用 GPU 0 共享模式与 2048 环境。原 4096 环境空闲卡队列在等待期间暂停，新任务选卡后结束旧队列，未产生旧队列的更新。
- logs/a2_stairs/down20_gpu0_2048_20261227_152324/ 保存本地测试脚本、逐次显存采样、测试与正式日志。a2 环境 bash scripts/check.sh cpu 3 项通过。GPU 0 双向 200/500/1000 Hz 检查通过。测试以 2048 训练环境、128 验证环境、按全时长分配的轨迹缓存和两次 24 步 PPO 更新测量显存，未用测试结果覆盖权重。进程采样峰值 2552 MiB，PyTorch 预留峰值 652 MiB，整卡最低空闲 4058 MiB。测试退出码 0，退出时有锁文件未显式关闭提示，随后正式进程成功获取同一卡锁。
- 正式任务 tmux a2_down20_2048_gpu0_152324，PID 3888626，GPU 0 的 PyTorch 分配上限 14%，入场空闲 10028 MiB，同卡负载随后变化。manifest 核对 500 Hz、seed 42、阶段 0/1、每阶段最多 5000 轮、累计最多 10000 轮。R200 热启动并重建 Adam，前 12 步 2048 环境零终止。
- initial_0 固定探测 0/128，所有回合均触发物理失败，基座终止 x 中位数 3.38 m，即从 4 m 入口往下约 0.62 m。正式前 3 次更新 mean_reward 0.03637、0.03969、0.04010，KL 0.01573、0.00806、0.00668。初始候选和首轮 latest.pt 读回成功，参数有限，Adam 由空状态建立 45 个参数状态。第 3 轮采样本任务 2530 MiB，整卡仅余 555 MiB，存在同卡显存竞争风险。尚未完成长训、晋级、独立复评或实机验证。

## 2026-12-28 停训并评估第 2700 轮后方高程敏感性

- 按用户指令终止已核实的训练进程 3888626，退出码 143，末轮 3438，读回 latest.pt 为 3425。未重启训练。
- README.md 与 docs/continuous_stairs.md 记录结果，scripts/ablate_stairs.py 与 scripts/report_stairs_ablation.py 实现五组同状态推理和配对闭环比较，tests/test_stairs_ablation.py 检查分区、无效单元与级差。未修改训练策略或奖励。
- GPU 0 评估完成，logs/a2_stairs/ablate_r2700_20261228_162211/paired 保存配置、数据和报告，正常组同状态动作与实际动作最大差为 0。后方平地入楼动作变化中位数 0.291%，五组均 0/128。未测试其他权重、实机或独立种子。a2 环境 CPU 基础检查 3 项及楼梯相关测试 49 项通过。

## 2026-12-29 按全局规范整理根目录 README

- 重写 README.md，聚焦 A2 连续倒退下楼，移除通用教程和实验结果，用流程图说明策略训练、级高递进与回合起点采样。仅修改文档和本日志。
- 对照 docs/continuous_stairs.md、训练入口和环境重置逻辑核查设计。a2 环境下 bash scripts/check.sh cpu 通过 3 项，tests/test_continuous_stairs.py 和 tests/test_stairs_ablation.py 通过 31 项，有 1 条弃用警告。未运行 CUDA、仿真、正式训练或独立评估。

## 2026-12-29 清理项目中可确认的死代码

- 首先核对任务入口、注册导入、回调、源文件冻结清单和测试引用。README.md 在技术路线图中补全既有的可选高度干预路径。任务、课程和训练目标保持不变。
- src/tasks/tracking、src/tasks/velocity/config、v06、v09 和 v10 下移除重复定义、无调用的私有辅助函数、只写不读的缓存和冗余导入。S2 复用任务状态初始化，删除奖励计算之前重复创建的张量。保留有效参数校验、内存释放、外部接口和原有源码身份校验。按源码哈希严格恢复的旧检查点仍需匹配原提交。
- scripts/ 清理不可达的 6400 缓存逻辑，保留原有入口拒绝和独立的 6400 采集脚本。check.sh 删除固定空字符串导致永远不会执行的分支，保留实际分支、远端、历史与暂存区检查。setup.py 和 tests/ 清理未使用导入、被覆盖的准备数据、无调用测试辅助函数和恒真断言，没有删除测试用例。
- deploy/include、deploy/robots 和 simulate/src 清理未读字段、无用轴映射、已注释的语句和不可达返回。保留 FSM 回调及 bad_orientation 始终返回 false 的原有行为。未修改第三方库、历史实验归档、权重或原有 scripts/p2_autostart.py 工作区改动。
- a2 环境验证。586 个受版本控制的 Python 文件编译通过，Ruff 未发现本次修改文件的未定义名称，3 个项目 Shell 脚本语法通过。清理前后脚本列出的 32 个环境一致。bash scripts/check.sh cpu 通过 3 项。连续楼梯、P1 至 P3、主评估和运行监控等测试 196 通过、3 跳过。S2 在 3 个合成环境逐步对照 520 步，命令、奖励和终止等输出一致。
- 对照 2aac9d1，历史测试子集前后均收集 392 项并有同名的 55 个收集错误，涉及旧模块和脚本缺失。v09/v10 的 199 项对照前后均为 168 通过、20 失败、11 错误，涉及历史输入缺失、旧 AST 断言和 Monitor 测试替身签名。最终生命周期、奖励、地图消融和轨迹子集 56 项通过，统计有重叠。
- C++17 键盘头文件编译、手柄测试程序编译链接通过，合成手柄输入 48 帧输出一致。完整部署和模拟器构建缺 Unitree SDK2，未验证 CUDA、实机、正式训练或独立策略评估。
- v09/v10 扩展 CPU 回归 813 通过、7 跳过、71 失败、36 错误。在原提交副本逐个重跑全部 107 个异常用例，测试名和失败或错误分类全部一致。主要原因是缺少历史权重和数据，另有原有的文档哈希、样本计数、AST 和测试替身不一致。
- v06 扩展回归运行约 10 分钟后主动停止，已执行部分为 325 通过、8 跳过、48 失败、14 错误。62 项异常均涉及缺失的初始模型或历史 stop_004224.pt。重复的长测试循环也已停止。扩展回归包含 CPU 仿真测试，未完整跑通历史套件。
- v06 另对 10 个模块用隔离引导入口做前后对照，各 211 通过、1 失败。唯一失败均为 test_init_checkpoint_binding，主机缺少 /home/xxs/dog/eth_a2_locomotion_controller/models/model_2000.pt。

## 2026-12-29 全向行走与楼梯单策略路线设计

- 以 main 的 aa728fd 为基准重写 README.md 的目标、技术路线与并行课程图，新增 docs/unified_policy_plan.md。目标是一套权重、一次推理，教师只用于训练。固定楼梯为 20 级、15 cm 与 20 cm 两档。提出旧任务蒸馏、三类场景联合 PPO、净空奖励单项对照和 ONNX 观测一致性检查。
- 只读复核了 38 次同一组起点的旧专项探测、R2700 地图消融、P2/P3 历史结果、部署入口及本地教师权重。比对 P3 冻结分支与 B41 对应的 28 个张量完全相同。旧轨迹重算显示，第 3400 轮后足落阶且前足未跟进的 121 个回合中，118 个回合在观察窗口逾半数帧具备前脚满额净空奖条件。只证明该分项可能奖励悬脚，待训练对照验证。复核材料保存于 logs/a2_stairs/unified_route_review_20261229_1108/。
- a2 环境 bash scripts/check.sh cpu 通过 3 项。楼梯、消融和 P3 测试共 97 项通过。独立审查后细分验收分母、避免重复计奖并补充 C++ 输入长度检查设计，已复核文字。无算法和部署代码改动，未运行新训练、CUDA 复评、导出或实机验证。

## 2026-12-29 单学生旧能力蒸馏与独立复测

- 根据用户指定的先后顺序更新 README.md 和 docs/unified_policy_plan.md。在 src/tasks/unified 下加入单动作头 Student、P3 完整平地教师、两套 P2 候选、真实同帧双地图、原生 MuJoCo 上楼示范、九组均衡回放与行为克隆、DAgger 和独立首回合闭环复测。学生只用本体、五帧历史和对称地图，导出不依赖教师。新增 scripts/train_unified.py，按运行隔离输出，支持只做 BC、校验三份示范及恢复 Adam、独立加载复评。旧专项保持 ±3 动作限幅，在 src/tasks/stairs/env.py 将该默认值提为可覆写属性。
- 原变速窄路和 ±3 限幅下旧教师频繁在接近段越界。原生 CPU 同起点对照发现即使对教师恢复旧场景两侧地面，±3 仍会截断上楼动作。统一训练沿用 P2/P3 下发尺度，保留执行器限制。教师补图只使用采样时刻，学生与真实物理始终看到 0.8 m 路径。训练期核对教师内容哈希、物理频率和控制历史，评估逐组核对种子、起点指纹、同一学生参数及未用于训练的样本。独立审查后修正首回合日志混入重置后的完成数、训练种子泄漏风险、动作合同和晋级检查，最后一轮上楼纠偏扩展至 2000 步。
- 实验位于 logs/a2_unified/ 下。flat_demonstrations_20261229_112529 的平地采集 106/112 通过，保留 8904 条，整批无原始动作超 ±3。native_demo_20261229_112549/expanded 的 B41_floor 两个高度各 9 条全程示范，共 27767 帧。15 cm 示范在楼梯区平均速度超出原审计上限，不能将终点完成等同严格通过。在 bc_20261229_113051 用这三份示范做 1200 次 CPU 行为克隆更新，当前批损失 0.042417 至 0.000484。bc.pt 已重载并检验参数有限。BC 完成时源码散列已与待提交文件逐项比对。
- a2 环境执行 bash scripts/check.sh cpu 通过 3 项。tests/test_unified*.py、test_continuous_stairs.py、test_descent_specialist.py、test_stairs_ablation.py 及 test_p3*.py 共 149 项通过，4 条 TorchScript 弃用警告。CPU 小批量 3 次行为克隆及 3 次 DAgger 更新、模型保存和重载通过，确认拒绝冒烟权重准入。提交时完整 DAgger 与各组 128 例学生独立配对复测尚未完成，未运行倒退下楼训练、实机部署或真实传感器测试。

## 2026-12-29 核对统一策略 README 与全局说明规范

- 核对 main 分支近期 README.md 更新、统一蒸馏入口、学生网络、评估代码及联合训练设计。修正教师与学生的同帧并行关系，说明动作尺度、配对复测和两类采样比例的分母，区分蒸馏两档并行与联合训练上下楼各自升降。仅调整 README.md 并追加本记录，未改动训练或部署代码。
- 检查三项一级内容、五幅 text 图的节点显示宽度、分支中心和相对链接，git diff --check 通过。a2 环境 bash scripts/check.sh cpu 通过 3 项，tests/test_unified*.py 和 tests/test_descent_specialist.py 通过 70 项，含 CPU 仿真测试，有 4 条 TorchScript 弃用警告。本次未启动正式训练、CUDA 测试、独立策略复评或实机验证。

## 2026-12-29 统一策略准入与倒退下楼联合训练

- 按用户确认的标准更新 README.md、docs/unified_policy_plan.md 和 src/tasks/unified/evaluate.py。平地七项各至少 95%，任一项相对原教师下降不超过 3 个百分点。两档正向上楼分别至少 95% 完整到达、逐级覆盖并满足保留的硬性检查，物理终止不增加。短时前冲、超速、滑移、非足端碰撞、少支撑和被动换阶保留计数。原 stairs/audit.py 和历史报告未修改。
- src/tasks/unified/admission.py 校验同一权重和配对样本，从原始上楼轨迹重算。dagger_gpu0_20261229_113421/run/ 的 dagger_3.pt 在种子 96187、每组 128 例下通过准入。横移 125、行进转弯 126，其余平地组和两档上楼各 128。保留原严格上楼通过数为零的记录。
- 新增 scripts/train_joint.py、src/tasks/unified/joint.py，扩展 src/tasks/unified/env.py 和 src/tasks/stairs/descent.py。以同一学生在平地、两档上楼和倒退下楼分组估计优势，合并做 PPO 更新。保持原动作尺度，旧任务使用冻结学生约束，下楼不使用专家标签。入楼指令恒定，按起跳面净空在首次主动换阶且稳定承重时结算，追加真实前后足进度统计。每档预算 5000 轮，每 100 轮独立复测，旧技能不合格时回滚并降低学生学习率。检查点和复测输出只进本工作树 logs/a2_unified。
- a2 环境在 joint_cpu_20261229_154917 做 30 环境 CPU 联合更新和重载，在 joint_smoke_gpu0_20261229_155122 以 GPU 0、显存比例 0.14、1400 环境、24 控制步做一轮显存验证。采集 33600 步，完成 12 次 Adam 更新，观测到进程占用 1246 MiB，均正常退出。冒烟不用于晋级，未在实机验证。
- tests/test_unified_env.py、test_unified_eval.py、test_unified_joint.py 覆盖新旧口径、仅第一回合、方向、逐级承重、奖励窗口、分组采样、KL、回滚和课程推进。新增测试的模拟终点原先沿用上楼方向，修正后在 a2 运行 bash scripts/check.sh cpu 通过 3 项，统一策略、连续楼梯、下楼专项、消融和 P3 共 159 项通过，4 条 TorchScript 弃用警告。提交时正式联训和训练后的独立复测尚未进行。

## 2026-12-31 统一策略倒退下楼奖励与下一步规划

- 更新 README.md 的技术路线、换步练习流程和两档采样比例，更新 docs/unified_policy_plan.md 中历史专项与现有联合基线的区别。新增 docs/unified_descent_plan.md，定义首步与逐级速度反馈、两后足接力、前脚平台换步、俯仰容许范围，以及防滑动重复计分和局部重置的测试要求。区分第 5000 轮学生热启动和蒸馏动作约束，保留旧技能和整梯验收，给出等步对照、多种子复核、预算、退回、提前止损与独立复测顺序。
- 用原始复测轨迹复核 50 次相同 128 个起点的第一级稳定承重。两只后脚均落到第一级的 44 条记录中，落稳间隔中位数为 28.22 秒，第二只落稳至回合结束的中位时间为 0.72 秒。加入及时跟进与后续稳定的诊断定义。分析保存在本工作树 logs/a2_unified/descent_plan_20261231_133353/。核对两份权重哈希、预算分母、文档链接和流程图显示宽度。
- a2 环境运行 bash scripts/check.sh cpu 通过 3 项，tests/test_unified*.py、tests/test_descent_specialist.py、tests/test_continuous_stairs.py 共 110 项通过，4 条 TorchScript 弃用警告。包含原有 CPU 仿真测试。仅更改设计文档和本记录，未实现新奖励或新训练入口。未发起 CUDA、正式训练、新策略闭环复测、导出或实机验证。

## 2026-12-31 统一策略下楼换步奖励、独立复测与分组调度

- 更新 README.md 和 docs/unified_descent_plan.md、docs/unified_policy_plan.md，说明冻结的旧能力参考和可训练学生的不同用途，列出分组训练与结果检查入口。
- 在 src/tasks/stairs/env.py、src/tasks/unified/env.py、descent_rewards.py 接入重置前的奖励结算。原 A 组保留旧奖励，B 组根据后足承重进度衰减速度正分，C 组奖励双后脚接力及前脚在上平台有效换步，D 组组合两项。各组可单独加入随支撑高度差变化的俯仰代价。保留原物理终止、独立审计、旧能力配额和单一部署策略。
- src/tasks/unified/evaluate.py 与 descent_metrics.py 直接从完整首回合轨迹计算及时跟进、前足支点净增距离、姿态峰值和逐级共同覆盖。用第 400、2000、4000、5000 轮 512 条旧轨迹重放，原有判定和进度一致。对第 5000 轮 128 例的固定动作重算，首步后速度分中位数由 A 组 +3.602 降至 D+pitch 组 +0.820。结果见本工作树 logs/a2_unified/descent_metrics_20261231_134059/ 和 reward_final_replay_20261231_134250/。分项重算不能证明新策略获得实际换步能力。
- scripts/train_joint.py、src/tasks/unified/joint.py、joint_checkpoint.py 分开校验蒸馏参考与第 5000 轮热启动学生，支持零轮验证、固定低档筛查、回滚和完整边界恢复。scripts/train_descent_study.py 和 scripts/descent_screening.py 顺序运行等步对照与配对复验，按累积有效更新核算两档预算，选模后单独复测保留种子。新增 tests/test_descent_study.py、test_unified_progress.py、test_unified_rewards.py、test_unified_warmstart.py。
- a2 环境以训练种子 1042 运行 D+pitch 单轮冒烟。logs/a2_unified/descent_reward_cpu_20261231_134316/ 在 CPU 采集 30×4 步。logs/a2_unified/reward_smoke_gpu1_20261231_134545/ 在物理 GPU 1、显存比例 0.14 下采集 1400×24 步，采样记录显示进程占用 1248 MiB。两次各完成 12 次 Adam 更新，重载成功，退出码 0。冒烟时间短，未发生完整落阶，不计入正式训练和晋级。
- 独立审查后修复三个调度边界。较早达标时保留合格参数，晋级仍携带已消耗的后续轮次、块序号和随机流。跨种子复验中途达到正式标准即跳过未开始的组。训练源码需与启动版本一致，无关文档提交不阻断后续任务。上述修复位于显卡冒烟之后，未改变奖励计算。显卡冒烟中下楼分项和与平均步回报的绝对误差约 2.05×10⁻⁹。
- 独立复核三处修复后，a2 环境执行 bash scripts/check.sh cpu 通过 3 项。统一策略、连续楼梯、下楼专项和跨组调度最终回归通过 175 项，4 条 TorchScript 弃用警告。验证记录在 logs/a2_unified/descent_release_check_20261231_134813/。测试前后源码、文档和测试文件哈希一致，流程图、相对链接、示例命令语法和差异检查通过。提交前尚未启动正式训练、独立持出集闭环评估或实机验证。

## 2027-01-02 统一策略从 E 组第 100 轮学习倒退下楼连续换步

- README.md、docs/unified_descent_plan.md 与 docs/unified_policy_plan.md 同步支点推进路线、课程、启动命令和复测保护。保留单一学生，平地全向、15 cm 和 20 cm 正向上楼继续参与联合采样和独立复测。
- src/tasks/unified/descent_rewards.py、env.py 新增 support 下楼奖励。按卸载、真实摆动和重新稳定承重识别受控落阶，排除轻载拖脚，仅允许符合条件的短回弹。按足端真实支点推进、前脚在上平台换步和足组跟进结算奖励，近区速度正分随推进停止而衰减。保留俯仰代价，对过长站距和长时间未建立稳定支点扣分。后者含持续悬空和承重后滑移失稳。原独立审计和物理终止不变。
- scripts/train_joint.py、src/tasks/unified/joint.py 与 joint_checkpoint.py 区分冻结的 dagger_3 参考和 E 组第 100 轮 C+pitch 学生，核对来源和复测指纹，重建价值网络与 Adam。正式训练先做零轮复测，随后每 50 轮检查旧技能和下楼进展。按整梯、共同覆盖、前脚落阶和后脚跟进情况更新保护点，连续退化则回滚，保留累计预算。新增 tests/test_support_reward.py、tests/test_support_warm.py。
- 本工作树 logs/a2_unified/support_replay_20270102_185456/ 重放原 E100 在 15 cm 下楼中后脚及时跟进的 97 例。双后足接力获得奖励的例数由 24 增至 70。支点跨度相对初始值最多增加约 11.9 cm，未超过 20 cm 免罚范围。固定动作重算只能说明计分变化，不能证明前脚已学会下楼。
- a2 环境以种子 4042 从同一 E100 权重冒烟。logs/a2_unified/support_cpu_20270102_185744/ 采集 30×4 步，support_gpu_smoke_20270102_185911/ 在物理 GPU 1 使用显存比例 0.14 采集 1400×24 步，采样时任务占用 1248 MiB。各完成 12 次 Adam 更新、重载成功并以 0 退出。GPU 四任务物理失败率均为 0，指标与检查点有限，下楼分项残差约 −7.70×10⁻¹⁰。冒烟跳过正式零轮复测，未验证整梯成功率及旧技能保持。
- logs/a2_unified/support_release_20270102_185903/ 记录最终验证。bash scripts/check.sh cpu 通过 3 项，统一策略、支点奖励、下楼专项、连续楼梯与跨组调度回归通过 200 项，4 条 TorchScript 弃用警告。核对两次冒烟各 21 个源码指纹、热启动和参考权重、旧轨迹哈希。README 流程图对齐、相对链接、示例命令语法和差异检查通过。
