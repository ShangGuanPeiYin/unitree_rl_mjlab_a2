# A2 R4 — 已审核的四足落脚预测与局部感知实现合同

用户批准实施；只改 `train/a2-multiskill-stairs` worktree。参考论文 Watch Your Step
及官方代码提交 `20009c33639a55c100c21e0c4747bec13b22f161`；借鉴概念，不导入 G1/IsaacLab
运行依赖。使用 G-only、cuda:1/rollout48/seed42。2026-12-02按用户要求支持4096或8096个环境。
R3 工程基线 d628a01，54 CPU tests pass；小批 GPU 验证不构成 R4 资源或技能证据。

2026-11-30 用户后续明确取消教师资格评估：新增 `--skip-teacher-evaluation`，信任当前固定权重并启用
原有窄范围辅助域，保存独立 `source=user_assertion/evaluated=false` 记录，不伪造评估通过。
学生开发/压力/终验、资源检查与既有费用保留；该选项写入实验身份，不能在恢复时默默切换。

## 任务、课程、预算

- 沿用既有真实几何、任务、奖励、234 final groups / 198 C dev groups、每组100/20及98%/90%
  (UP dev95%)、STOP/CHAIN分层规则。任务是UP/DOWN/FLAT/ROUGH/STOP/STAND/CHAIN。
- A cap500：UP30/DOWN10/FLAT35/ROUGH10/STOP15%；B cap1500：25/25/20/15/15%；
  C cap2000：16/20/16/16/12/CHAIN20%。原DOWN四级、平台宽度随机化及G保持。
- 正式 config 自始 rounds=4000；pilot是外部事务的 stop_after=300，不改变恢复身份。
- 8096环境时每臂 pilot 物理 charged cap=116582400；winner learning cap=1554432000；
  三臂项目 learning cap=1787596800（4600轮等价上界）；已执行/不确定/崩溃步不退款。
  新4096实验的臂和阶段额度按4096×48×轮数计算。显式检查点续训记录旧配置和账本，
  已完成轮数沿用原环境数的费用，剩余轮数使用新环境数。
  A 在300晋级后剩200额度作废；无故障最多 winner3800+两臂300=4400，不能再分配弃用额度。
- 所有资格/开发/最终/压力/工程物理费用共享500000000上限，engineering子上限2000000。
  每个阶段 charged也不得超过本阶段额度。预算不足不扩大、不减少分母、不自动降训练N。

## 地图与环境接口（环境agent拥有env.py/contacts.py/map.py）

- `MapFrame`保存raw world height、valid、sample position/yaw/time、episode identity。
  新地图48x30，x[-1.2,1.2],y[-.75,.75]，5cm cell centers，10Hz。
- clean legacy40x30 crop为新图x索引8:48，保持旧sample-z编码/valid/age/刷新边界。
  旧teacher和迁移旧CNN只读取此clean legacy；critic可读clean full48；actor最终读published。
- 未来4x3x7x7、当前FK支撑4x3x5x5，含height/valid/age。每个patch格点在当前yaw轴上，
  都转换当前yaw->world->sample frame，再最近邻gather。高度当前base-z归一1.5、clip±1。
  越界0/0/1；不边缘复制、不每步几何补样。raw高度不能先clip再改参考高度。
- FK的完整3D必须经Rz(-yaw)*R_body再取XY。anchor顺序固定FL/FR/RL/RR。
- 支持 `perception='legacy'|'full'|'heuristic'|'fpm'`：legacy用于旧teacher资格与基线测试，
  full/heuristic/fpm用于R4。默认明确由构造调用传入；teacher/evaluator不可误用R4 obs。
- 最小观察字典由环境与learning直接协调后固定：保留proprio[45],history[5,45],route_error[3],
  privileged[35]；legacy heightmap[3,40,30]，新clean/full/published map及局部patch各有独立key。
  推荐future_patches[B,4,3,7,7],support_patches[B,4,3,5,5],future_xy[B,4,2],
  support_xy[B,4,2],event_score[B,4]；不是此前3x3 support的716维，最终为908原始局部值。
- `teacher_observe()`必须给native旧dict；`set_fpm()`接受frozen predictor及immutable版本。
  observe幂等不推进label/clock；set_fpm切换重建patch缓存而不增加physics步。
- `shadow_snapshot`提供有限原始map/poses/history/route用于同状态重新采候选patch；
  不用物理step，不读取未来信息。与learning协商纯snapshot->candidate obs适配器。
- 首个合格FPM前用Heuristic：p_yawFK + .25*(cmd_xy+wz*J*p_yawFK)，
  event_score=1 iff norm(cmd_xy)>.05 or abs(wz)>.1，否则0；p不代表安全。
- 251..300共同线性噪声日程，之后强度1；episode级delay均匀{0,.1,.2}s，bias各轴U±.02m，
  dropout rate U[0,.05]。每地图refresh独立Bernoulli丢格，缓存期间不重抽。
  delay是额外发布延迟，总age可达.28s。reset清空队列，没到期本episode图时全invalid。
- teacher始终clean legacy，critic clean full；三臂一致，privileged清楚标识；未来真机替换mapprovider。
- 新FPM触地通道独立读200Hz原始contact，不复用现有safe/top-face过滤后的均值point。
  离地总upforce<2N持续4substep armed；normal.z>.5且upforce>5N持续2substep确认；
  选最大upforce的实际接触点，平局geom id/point词典序；记录first_time和confirmed_time。
  用first_time判strict future，每physics_step_id只更新一次。踩边保留，纯侧撞不是承重落足。
  输出动作前state/pose、episode/request/physics ids、触地事件供FPM采集；不送actor真实contact。

## 模型、标签、FPM监督（learning agent拥有model.py/learning.py/fpm*.py）

- FPM input现有5x45 history含当前，225->128->128->12，LayerNorm+LeakyReLU(.1)。
  output4足XY+4logits；XY为预测时刻base/yaw坐标的下一真实接触点。无真值线速度/地形输入。
  independent norm用train split mean/std；command维固定0均值/尺度(1,.5,1)，其他std floor1e-3。
- H=2秒=100控制步。当前支撑足先离地再落地；对角同时事件分别保留足identity。
  已观察到H内同episode触地：XY mask1/event1；完整H无事件：XY mask0/event0；
  截断/reset/首次外部request改变/观察版本变化前没观察满H：两mask0。
  已发生正例只需早于边界。ramp内部连续执行command变化不视为新request。初始history不足4帧不作起点。
- PPO权重每轮允许更新，明确标签是近期实际行为混合，记录每帧policy_version。
  FPM/alpha/课程稳定至少4轮(192步)；不能截断每个PPO update导致无100步负例。
- 紧凑CPU ring最多16轮，存每帧45state、pose、ids及事件，不存每帧full map；历史按需拼。
  train最多500000起点，validation自然采样独立；非平面8个训练terrain seeds按6/2分组；
  flat/platform/固定stairs按episode initseed哈希80/20。同episode不可跨split。
- 逐足valid mask平均后按active task等权（空项跳过）；loss=Huber(delta=.01)/.01+.05 BCE。
  Adam5e-3 batch1024 epochs25，每次从头拟合；独立fit RNG，不扰动policy sampler RNG。
- 拟合请求轮4,24,48,100,148，其后每100轮；课程改变后积满4轮也请求。
  不足数据保持old FPM/alpha继续积累，不算拒绝，不补假label或暗加物理采样。
- 每active移动语义域(UP,DOWN,FLAT,ROUGH；CHAIN按phase并入)×足validation>=200正例与200完整窗口；
  STOP/STAND hold每足>=200完整无事件窗口，不要求XY正例。bootstrap未证实所有当前训练域时alpha维持0。
- 发布gate：in_fov_xy_rate>=.99（纯几何范围，不能混入人为drop）；inFOV正例patch位置coverage>=.90，
  且>=max(Heuristic,固定参考FPM)-.02，及>=current-.02。分母不可按p/drop删；event p>=.5召回>=.95；
  Brier<=min(current,固定参考)+.02，自然类别分布。固定参考首次alpha1 FPM，之前Heuristic；同当前holdout重算。
  真实无表面、层级高度不一致、valid availability单列，不能假装99%实际有效图。
- 最多4096任务等额shadow样本保留raw MapFrame/采样/current pose/history/route。
  gate KL=mean(.5*sum_j12(((mu_new-mu_old)/std_current)^2))<=.01；
  P99 per-sample max_joint abs(mu_new-mu_old)<=.15。FPM与alpha同边界要合并验证一次再原子发布。
- 未来每足149->64->32共享MLP乘event_score；支撑每足77->32->16共享MLP；
  concat4*32+4*16+4scores=196->128->64。ELU用于perception encoder，独立源FPM网络如上。
- Full也用新48x30 encoder->64，保留原CNN结构但输入展平768，S1旧CNN40x30作为临时frozen bridge。
  Full/Heuristic/FPM均由S1 round400完整common actor/history/route/normalizer/std起点。
  z=(1-alpha)*frozen S1map64 + alpha*new64；alpha0动作exactS1，alpha1 local actor不读任何full map。
- Critic用clean48x30 +旧priv/history/route；旧兼容层复制、final value head0、新Adam；1–5轮真实norm校准。
- 6–50主体frozen，仅critic与新perception学习。shadow alpha1前向用于迁移，不能执行/写入旧PPOlogp。
  FeatureLoss=.1*(1-alpha)*mean(((znew-zS1)/s_z)^2)，s_z前5轮源feature std，floor.1；
  shadow actionloss仅有资格域，std用frozen S1。alpha1后featureloss退出。
- 51+ PPO全actor，epochs5/logicalminibatches4/micro256/lr3e-5/gamma.99/gae.95/clip.2/entropy.003/std.05-.30。
  alpha首次52轮末提+0.04，以后每4轮提，最多1；拒绝保持旧值并继续适配。pilot最迟240达到1。
  真实rollout48内FPM/alpha固定；必须存actualobs禁止旧batch用新版重算；FPM不接PPO/BC梯度。
- BC仅qualified域，从51轮S1 .02/ETH .05线性至500轮0，sourceS1 std做统一归一。

## 评估与对照（evaluation agent拥有cases/evaluation/teachers/experiments）

- teacher保留127group(27S1+100ETH)每组20，组>=19/20，域全部覆盖组通过才开BC；
  domain失败关闭对应auxiliary，不阻塞PPO。三臂可共享绑定同env/adapter/source/code的资格receipt。
- quick24×20：UP6(W.8/4,N10/20/40,v.5)；DOWN4(W.8/4,N2/4,v-.15,rise.08)；
  FLAT4(+x.6,-x.15,+y.25,+yaw.5)；ROUGH2(2cm,+x.6/-x.15)；
  STOP4(flat/platformW.8H2×instant/ramp，原case的分层precommands)；
  STAND4(flat/2cmrough/platformW.8H2/platformW4H8)。
- sentinel12×10：DOWN3 N10/20/40 W.8 -.3；ROUGH8cm两组+x.6/+y.25；platformW.8H8 STOP两mode；
  STAND同platform1；CHAIN4 W.8/4×N10/40，上下速度(.5,-.3)。只诊断、不进pilot排名。
- pressure20×20，dev/final种子独立。12感知组：四基础case×三感知设置。
  基础case=UP N10W.8 rise/run.2 command+.3；DOWN同-.3；ROUGH8cm STOP instant pre/restart+.3 hold20s；
  PLATFORMW.8H2 STOP ramp2 pre/restart+.3 hold20s。
  感知=ideal、额外delay.2、固定XY平移长度.02m四轴方向按episode均衡+每refresh5% Bernoulli dropout。
  另外8OOD=UP/DOWN×W.8/4×(.16/.25,.22/.18)，N10，UP+.5 DOWN-.3，ideal；OOD几何不进训练。
- 各臂顺序Full->Heuristic->FPM；pilot固定A0，50/100/150/200 quick；250/300 full A0；
  150/300 sentinel；300 pressure_dev。资格=alpha1+真实资源admission+250/300全部A组过门。
- pilot rank lexicographic：300 A各task mean的最小值、task等权mean、pressure最差组、pressuremean、
  negative臂总墙钟(包括相同应做评估/fit，统一排除共享教师资格)、negative实测single-env推理P95；
  推理计时含预测器、局部patch重采和actor，不含物理及mapprovider。完全平局Full/Heuristic/FPM顺序。
  不人工优先FPM；无资格候选停止，后续B/C失败不得暗中完整训练另外两臂。
- winner恢复原300checkpoint，原子记录选择、checkpoint/report SHA与两次A证据，然后直接B1，A剩额度作废。
- winner原课程每100轮full dev最多37次。C内部400/800/1200/1600/2000五时点，若已连续2次coredev通过，
  跑pressure_dev；同checkpoint core资格+pressure各组18/20才参与best，最多5次压力选择。
- final固定234×100一次，每组98/100且STOP/CHAIN分层原规则；pressure_final20×20一次各组18/20。
  earlyfall/timeout全计；final不能反选模型；single seed pilot不声明统计优势。
- 预先生成调用预算：资格1/quick12/fullA6/sentinel6/pilotpressure3/winnerfulldev<=37/
  Cpressure<=5/final1/pressurefinal1/engineering<=2m；按每batch max_steps×lanes含padding计上限，
  全评估费用共500m，超界preflight拒绝；实际每步reserve/commit，失败未执行余量不盲退款。
- 新checkpoint load_policy严格按architecture/perception/FPM/alpha配对加载；不找目录最新FPM。

## 控制器、资源、恢复、交付（root拥有spec/state/train/resources/CLI/video/docs）

- 公共配置新增perception enum full/heuristic/fpm；新recipe/schema隔离R3，旧R3只作baseline不可恢复。
  CLI新增pilot编排；train恢复冻结选择或特定已绑定臂；eval/play加载checkpoint实际模式不能临时覆盖。
- checkpoint每完整round保存；保存model/learner/FPM/norm/version/alpha/contracts/optimizer/RNG/
  curriculum/sampler/qualification/ledgers/资源/选择事务。FPM拟合结束后才落盘；中断拟合复用旧accepted。
  未完成CPU ring/shadow不进入checkpoint：恢复明确清空，并记录evidence_pending，重新新episode采集；
  已完成拟合artifact可单独保存SHA审计；不跨reset补未来label。
- checkpoint先持久化，再写带checkpoint SHA的metrics；资源证据先按轮取最新attempt，再核对快照。
  首次alpha1轮数保存在supervisor checkpoint，恢复门槛从快照audit读取，不信可能滞后的progress。
- GPU UUID lease保护，GPU1顺序工作。2026-12-02按用户要求取消GPU占用率上限，
  继续记录整卡显存峰值，主机可用内存要求为8GiB，
  覆盖training/eval/play。alpha1后5个jointPPO+save/restore才准入；FPM额外满16轮ring/fit/shadow验证。
  Full/Heuristic只验证自身实际路径；FPM要求同轮满ring拟合和shadow，不拼接不同轮的峰值证据。
- 输出training/compare reports、frozen manifests/cost ceilings、checkpoint metadata、predictor error/coverage、
  各域成功率、带未来/实际落脚及patch叠加的play视频。代码/文档/log提交push；weights/data/runs不入Git。
- 关键测试：source exactness/shadow gradients；perfoot simultaneous/contacttime/censor/reset/request;
  current yaw vs old map sampleframe nonzero roll/pitch/yaw90; queue invalid reset;
  combined hot swap/oldbatch immutable; crash charge/paired restore; exact counts/budgets/selection/holdout。
