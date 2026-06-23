# 3D Fourier open-cage RL 工作区

这个目录现在只保留一条主线：用自包含脚本 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py) 生成、训练、筛选外扩 Fourier open-cage 钨发射体候选。

核心口径如下：

- 高度固定为 15 mm。
- 上下两侧电极接触圆直径固定为 5 mm，并且必须与器件连接。
- 材料体积匹配初始 5 mm 直径、15 mm 高圆柱。
- 工作电压按 100 V 代理筛选。
- 最终外径不再强制限制为 5 mm；这是后来明确的规则解释。
- 当前几何是单根连续串联管路，不是多个孤立件，也不是纯装饰笼子。
- 当前温度、辐射、寿命仍是代理模型结果；全分辨率导出阶段已加入参考 FirstOrder/RDSF 口径的侧壁-only radiosity-style escape audit，但最终评分口径仍必须再用 FirstOrder、RDSF 或 ANSYS 做高保真校核。

---

## 当前目录里哪些文件有用

### 主入口

- [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py)：当前 3D 主脚本。它已经把几何生成、代理物理、Gymnasium/PPO 训练、reward 分解、hard gate、candidate pool、多样性导出、STL/CSV/JSON/SVG 输出都合并在一个文件里。

### 文档和规则

- [`README_3D.md`](README_3D.md)：当前说明文档。
- [`技术方案总结.md`](技术方案总结.md)：方案总结。
- [`赛事规则.md`](赛事规则.md)：赛题规则摘录。
- [`交接文档`](交接文档)：交接资料。

### 自动生成输出

- [`outputs_3d/`](outputs_3d/)：运行 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py) 后生成的结果目录。这个目录可以删除后重跑，不属于手写主代码。

以前那些几何测试、扫描、ladder 审计、旧 RL 参考脚本已经不作为 3D 主线入口使用；有价值的逻辑已经吸收到 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py) 里。

---

## 从初始圆柱一步步走到当前构型

### 1. 初始圆柱：规则基准，不是优化终点

最初的基准件是 5 mm 直径、15 mm 高钨圆柱。它的作用是提供：

- 固定高度和电极接触基准。
- 等体积约束的体积基准。
- 初始 0–3 μm 辐射、温度和寿命对比基准。

当前脚本里使用的基准代理值包括：初始体积约 294.52 mm³，初始侧面积约 235.62 mm²，基准 0–3 μm 辐射约 447.99 W，基准侧壁温度约 2933.90 ℃。

### 2. 一维 Fourier 半径曲线：能解释傅里叶，但物理上容易变成细 neck

第一条路线是沿高度方向写半径曲线，让半径随 z 方向按 Fourier 模式起伏。这个方向能证明“Fourier 参数化可以改变电阻和温度分布”，但实际暴露出关键问题：

- 如果仍想在 100 V 下让电阻足够大，一维轴对称曲线往往需要微米级细 neck。
- 赛事/制造尺度更合理的最小特征约 0.1 mm，不能把微米 neck 当正式方案。
- neck 过细会带来电流密度、寿命、网格和可制造性问题。

所以一维 Fourier 不是最终路线，只保留“用少量参数连续描述形状”的思想。

### 3. 2.5 mm 半径包络内的三维热岛和 ladder：尝试增加路径，但 packing 不够

随后尝试把材料从单根圆柱改成三维串联路径、热岛、折返 ladder 或多层路线，目标是：

- 延长电流路径，提高 100 V 下的等效电阻。
- 增加可见辐射面积，提高 0–3 μm 输出。
- 避免局部极细热点，提高寿命。

但如果还把外轮廓误认为必须塞回原始 2.5 mm 半径内，会遇到数量级瓶颈：

- 路径不够长，电阻不够，100 V 下容易过热。
- 强行增加层数和折返会导致 clearance 变差，短路/粘连风险上升。
- 内层互相遮挡，可见面积不够，辐射收益打折。
- 很多候选只是把体积变成 passive reservoir，并没有真正进入有效串联路径或可见热面。

这一阶段的价值是把失败原因暴露清楚：问题不是多扫几个小参数就能解决，而是宏观架构容量不够。

### 4. 规则重新澄清：外径不是 5 mm 硬限制

后来重新确认规则：固定的是高度 15 mm 和两端 5 mm 直径电极接触圆，并没有要求最终器件外径仍限制在 5 mm。

这一步很关键。它把问题从“在原始圆柱包络里塞长路径”改成“保持电极和体积不变，但允许向外展开形成开窗结构”。

### 5. 外扩 open-cage：把材料变成可见、连续、长路径的开笼结构

当前构型是外扩 Fourier open-cage：

1. 下端保留 5 mm 电极 pad。
2. 从下电极接出一根连续管路。
3. 管路向外扩到约 5–7 mm cage 半径。
4. 在 15 mm 高度内分成 3–4 个错相径向层。
5. 每层绕 10–14 圈，并叠加非零 Fourier 径向扰动。
6. 最后回到上端 5 mm 电极 pad。
7. 通过求解管半径保证总材料体积等于初始圆柱。

它解决的是前面几步的核心矛盾：

- 外扩后路径长度可到约 1 m 量级，不再依赖微米 neck。
- 开笼外露，平均 visibility 很高，自遮挡损失很小。
- 管半径约 0.3 mm 量级，比 0.1 mm neck 更合理。
- 单根连续路径保证上下电极之间没有虚假的并联捷径。
- 体积用解析体积匹配，不靠无效储料凑体积。

### 6. 为什么不追 2950 ℃ 默认点

曾经尝试把温度推到 2950±40 ℃，这样 0–3 μm 辐射会更高。但按当前寿命代理，2950 ℃ 附近的寿命比容易低于 0.30 或低于 0.50，拿不到寿命高分档。

后来按评分优先级重排：

1. 先保证寿命比尽量 ≥0.50，拿寿命满分档。
2. 再保证 0–3 μm 辐射提升 ≥30%，拿能量/辐射提升满分档。
3. 再控制迭代次数、温度预测、辐射预测、寿命预测、自遮挡、电流密度和 clearance。

所以当前默认候选温度更偏 2700–2800 ℃，不是因为忘了升温，而是为了优先满足寿命得分。

---

## Fourier 到底用在哪里

当前不是普通圆柱，也不是简单螺旋线。Fourier 体现在 open-cage 中心线半径的周期扰动里：

- 基础层半径由 cage 半径和层间距决定。
- 每一层的圆周角 theta 前进时，半径会叠加一阶和二阶 Fourier 径向扰动。
- 层与层之间还有相位错开，避免所有路径在同一角度堆叠。

对应实现位置：

- [`python._layer_radius()`](rl_fourier_open_cage_emitter.py:397)：计算每一层的 Fourier 径向扰动。
- [`python._layer_points()`](rl_fourier_open_cage_emitter.py:406)：把 Fourier 半径函数展开成三维中心线点。
- [`python.build_centerline()`](rl_fourier_open_cage_emitter.py:424)：把电极 pad、过渡段、多层 open-cage 路径串成一根连续中心线。
- [`python.solve_tube_radius_mm()`](rl_fourier_open_cage_emitter.py:475)：根据总路径长度反解管半径，使材料体积匹配初始圆柱。

---

## RL/PPO 思路单独说明

### 这是什么类型的 RL

当前 RL 是参数化强化学习，不是自由体素拓扑 RL。也就是说，它不会让智能体随便长出任意形状，而是在“Fourier open-cage 这个合理构型族”内部自动选参数。

这样做的原因是：比赛需要能解释、能导出、能复核的构型。完全自由拓扑虽然看起来更 AI，但很容易产生不可制造、不可网格化、不可解释或违反电极约束的形状。

### 智能体动作是什么

PPO 每一步输出 7 个动作，脚本把动作映射到真实几何参数：

| 动作 | 含义 |
|---|---|
| open cage radius | 外扩笼半径，控制外径和路径展开空间 |
| layer count | 径向层数，当前四舍五入到 3 或 4 层 |
| turns per layer | 每层圈数，当前约 10–14 圈 |
| layer radial pitch | 层间径向间距，影响 clearance 和自遮挡 |
| radial Fourier amplitude 1 | 一阶 Fourier 径向扰动幅值 |
| radial Fourier amplitude 2 | 二阶 Fourier 径向扰动幅值 |
| layer phase offset | 层间相位错开，降低堆叠和遮挡 |

动作范围写在 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py:1025) 附近。

### 每一步怎么自动迭代

一次 PPO step 的流程是：

1. 策略网络给出一组连续动作。
2. 脚本把动作映射为 open-cage 几何参数。
3. 生成中心线、管网格、电极 pad，并求解等体积管半径。
4. 用代理物理模型计算 100 V 下的电阻、功率、温度、寿命、0–3 μm 辐射、自遮挡、clearance 和电流密度。
5. hard gate 判断是否违反基本约束。
6. reward breakdown 计算各项加分和扣分。
7. 当前候选、动作、指标、reward 分项写入训练日志。
8. PPO 根据这些 reward 更新策略分布，让后续动作更偏向高分区域。
9. 所有候选进入 candidate pool，最后不是只取最后一步，而是从全候选池里选最优并导出多样化 top-k。

对应实现位置：

- [`python.FourierOpenCageEnv`](rl_fourier_open_cage_emitter.py:1699)：Gymnasium 环境。
- [`python.FourierOpenCageEnv.step()`](rl_fourier_open_cage_emitter.py:1727)：一次动作到几何、指标、reward 的完整评估。
- [`python.reward_breakdown()`](rl_fourier_open_cage_emitter.py:1255)：reward 分项。
- [`python.hard_gate_status()`](rl_fourier_open_cage_emitter.py:1174)：基本硬约束。
- [`python.final_export_gate_status()`](rl_fourier_open_cage_emitter.py:1218)：最终导出门槛。
- [`python.apply_radiosity_style_audit()`](rl_fourier_open_cage_emitter.py:714)：全分辨率复评阶段的 sidewall-only radiosity-style 自遮挡/escape 审计。
- [`python.save_candidate_pool()`](rl_fourier_open_cage_emitter.py:1890)：候选池、多样性筛选和 FirstOrder 回填模板。
- [`python.train()`](rl_fourier_open_cage_emitter.py:2060)：PPO 训练、全分辨率复评、最佳候选选择和输出汇总。

### reward 不是单纯追温度或路径长度

当前 reward 的优先级是按比赛得分写的：

1. 先把 Tmax ≥3000 ℃ 的候选强惩罚。
2. 寿命比 ≥0.50 给最高优先级奖励，因为这是寿命 10 分档。
3. 0–3 μm 辐射提升 ≥30% 给高奖励，因为这是能量/辐射提升 10 分档。
4. 自遮挡要低。
5. clearance 要有余量，不能短路或粘连。
6. 电流密度代理不能过高。
7. 体积误差必须很小。

门槛写在 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py:1084) 附近。

### 它和网格扫描有什么区别

网格扫描是提前列好一批固定组合，然后逐个计算。PPO 是策略网络在连续参数空间里采样动作，根据 reward 更新采样分布，再继续试新的组合。

不过也要诚实说明：当前是 open-cage 家族内部的局部参数 RL，不是从空白空间自由发明拓扑。它的价值在于自动迭代可解释参数，并且保留完整训练日志、reward 分解和候选池，方便讲清楚“每一步为什么变好或被淘汰”。

---

## 怎么运行

在当前工作区根目录运行增强版默认流程：

```cmd
C:\Users\Gu-02\miniconda3\envs\ansys\python.exe 3D\rl_fourier_open_cage_emitter.py
```

当前默认不再是十几秒的 480-step 快速候选生成，而是更完整的多阶段流程：

1. 用更高训练分辨率跑 4096 个 PPO timestep。
2. 从全训练候选中先按 score 和 diversity 取 top-N。
3. 对 top-N 做全分辨率几何复评。
4. 做非局部中心线 clearance 审计，避免只看简单轴向/径向 pitch。
5. 做参考 FirstOrder/RDSF 口径的 sidewall-only radiosity-style escape audit，重新估算可逃逸面积、自遮挡、温度、0–3 μm 辐射和寿命。
6. 做 visibility/emissivity 保守扰动 stress audit。
7. 再导出 [`best_rl/`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/) 和 [`candidate_pool/`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/)。

如果只想保留比赛“≤500 次迭代”叙述，可以显式用 480：

```cmd
C:\Users\Gu-02\miniconda3\envs\ansys\python.exe 3D\rl_fourier_open_cage_emitter.py --timesteps 480 --full-rerank-top-n 16 --robust-stress-cases 2
```

如果只想冒烟测试程序是否能跑通，可以用：

```cmd
C:\Users\Gu-02\miniconda3\envs\ansys\python.exe 3D\rl_fourier_open_cage_emitter.py --timesteps 16 --episode-steps 8 --n-steps 8 --batch-size 8 --train-samples-per-turn 8 --train-tube-theta 6 --export-samples-per-turn 10 --export-tube-theta 8 --full-rerank-top-n 3 --robust-stress-cases 1 --candidate-pool-export-size 2 --output-dir 3D\outputs_3d\fourier_open_cage\rl_enhanced_smoke
```

如果希望脚本导出 best 后立刻调用复制进候选目录的 FirstOrder 脚本，可以加：

```cmd
C:\Users\Gu-02\miniconda3\envs\ansys\python.exe 3D\rl_fourier_open_cage_emitter.py --run-firstorder-best
```

这个选项可能明显变慢，取决于 FirstOrder/MAPDL 环境是否可用。常用参数入口在 [`python.parse_args()`](rl_fourier_open_cage_emitter.py:2256)。

---

## 输出文件怎么看

默认输出目录是 [`outputs_3d/fourier_open_cage/rl_open_cage/`](outputs_3d/fourier_open_cage/rl_open_cage/)。

主要输出：

- [`rl_fourier_open_cage_summary.json`](outputs_3d/fourier_open_cage/rl_open_cage/rl_fourier_open_cage_summary.json)：总摘要，包含训练预算、运行耗时、动作范围、gate、全分辨率 rerank、radiosity-style escape audit、stress audit、最佳候选和 truth boundary。
- [`rl_fourier_open_cage_training_log.csv`](outputs_3d/fourier_open_cage/rl_open_cage/rl_fourier_open_cage_training_log.csv)：每一步 PPO 候选的 action、reward、reward 分项、gate、指标。
- [`ppo_fourier_open_cage_model.zip`](outputs_3d/fourier_open_cage/rl_open_cage/ppo_fourier_open_cage_model.zip)：训练后的 PPO 模型。
- [`best_rl/`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/)：全分辨率复评后的当前最佳候选导出。
- [`candidate_pool/`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/)：多样化候选池和 FirstOrder 批量回填模板。

当前 best 目录中重点文件：

- [`final_design.stl`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/final_design.stl)：当前可查看的最佳 STL 别名。
- [`fourier_open_cage_rl_best_concept.stl`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_concept.stl)：同一最佳候选的概念 STL。
- [`fourier_open_cage_rl_best_preview.svg`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_preview.svg)：二维预览和关键指标图。
- [`fourier_open_cage_rl_best_centerline.csv`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_centerline.csv)：中心线点。
- [`fourier_open_cage_rl_best_segments.csv`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_segments.csv)：路径分段。
- [`fourier_open_cage_rl_best_metrics.json`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_metrics.json)：最佳候选全分辨率代理指标，包含 radiosity-style escape、自遮挡和 zero-row risk 诊断字段。
- [`FirstOrderLifeProxy.py`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/FirstOrderLifeProxy.py)：复制到候选目录的 FirstOrder/RDSF 校核脚本。

候选池重点文件：

- [`candidate_pool_manifest.json`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/candidate_pool_manifest.json)：多样化 top-k 候选、gate 状态、full-resolution score、radiosity-style audit、robust stress audit 和文件索引。
- [`firstorder_batch_results_template.json`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/firstorder_batch_results_template.json)：后续跑 FirstOrder/ANSYS 后回填真实指标的模板。

---

## 增强版相对旧快速版多了什么

现在 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py) 不再只给一个快代理候选，而是多阶段筛选：

| 模块 | 作用 |
|---|---|
| 更长 PPO 默认训练 | 默认 4096 step，策略网络和候选池更充分 |
| 更高训练/导出分辨率 | 默认训练 `samples_per_turn=22, tube_theta=12`，导出 `samples_per_turn=36, tube_theta=24` |
| 全分辨率 rerank | 先训练，再对 top-N 用高分辨率几何重新算指标和 score |
| 非局部 clearance audit | 检查 open-cage 活跃路径之间的近邻距离，减少隐性自交风险 |
| radiosity-style escape audit | 参考 FirstOrder/RDSF：只把管侧壁当辐射面，不给 pad/cap 额外辐射面积，用黑体外包络 escape factor 近似复核自遮挡 |
| conservative stress audit | 对 visibility/emissivity 做保守扰动，看候选是否对遮挡和发射率假设过敏 |
| FirstOrder handoff | best 和 candidate 都复制 FirstOrder 脚本，可选 `--run-firstorder-best` 直接调用 |
| 耗时记录 | summary 写入总耗时、PPO 耗时、全分辨率复评耗时 |

因此如果现在仍然十几秒跑完，通常说明你用了很小的 `--timesteps` 或没有开启 FirstOrder；默认 4096 step + rerank + radiosity-style audit 会明显更慢，但仍不会像完整 ANSYS 那样每一步都耗时几小时。

---

## 当前 radiosity-style 版冒烟测试结果

一次小步数冒烟测试命令已通过，用于确认 radiosity-style audit 链路完整，不代表最终默认训练结果：

```cmd
C:\Users\Gu-02\miniconda3\envs\ansys\python.exe 3D\rl_fourier_open_cage_emitter.py --timesteps 16 --episode-steps 8 --n-steps 8 --batch-size 8 --train-samples-per-turn 8 --train-tube-theta 6 --export-samples-per-turn 10 --export-tube-theta 8 --full-rerank-top-n 3 --robust-stress-cases 1 --candidate-pool-export-size 2 --output-dir 3D\outputs_3d\fourier_open_cage\rl_radiosity_smoke
```

输出摘要：

| 指标 | 冒烟测试值 |
|---|---:|
| 记录候选迭代 | 16 |
| 全分辨率 rerank 数 | 3 |
| candidate pool 导出 | 2 |
| Tmax 代理 | 2739.24 ℃ |
| 最小寿命比代理 | 0.942 |
| 0–3 μm 相对基准 | 5.291× |
| 自遮挡损失代理 | 0.1050 |
| radiosity escape factor | 0.8950 |
| radiosity zero-row risk fraction | 0.0 |
| 最小 clearance 代理 | 0.610 mm |
| 非局部中心线 clearance 代理 | 0.621 mm |
| hard gate | pass |
| final export gate | fail，小步数候选的 radiosity-style 自遮挡超过当前 0.08 门槛 |

这次 fail 是小步数冒烟候选在更保守的 radiosity-style 自遮挡复核下被压下去，说明 audit 已经接入 gate；正式结果应以默认 4096 step 重新跑出的 [`rl_fourier_open_cage_summary.json`](outputs_3d/fourier_open_cage/rl_open_cage/rl_fourier_open_cage_summary.json) 为准。

---

## 辐射和自遮挡现在怎么处理

最新版本把辐射/自遮挡分成两层：

1. PPO 训练内层仍用轻量代理，避免每个 step 都跑完整视因子或 MAPDL。
2. 全分辨率 rerank、best 导出和 candidate pool 导出阶段会调用 [`python.apply_radiosity_style_audit()`](rl_fourier_open_cage_emitter.py:714) 做更严格的复核。

这个 audit 吸收了 FirstOrder/RDSF 里最关键的口径：

- 只统计管路侧壁作为辐射面，不把 pad 顶/底帽面当额外高效辐射面积。
- 用显式黑体外包络的思路，把“向环境逃逸的份额”写成 area-weighted escape factor。
- 根据分段中心线、切向、径向外法向、距离和相互投影面积估算 tube-to-tube occlusion，不再只相信固定 visibility 常数。
- 输出 `radiosity_enclosure_escape_factor_area_weighted_proxy`、`radiosity_self_view_loss_proxy`、`radiosity_occlusion_mean_proxy`、`radiosity_occlusion_max_proxy`、`radiosity_viewfactor_zero_row_risk_fraction_proxy` 等诊断字段。
- 用 audit 后的 escape factor 重新计算温度、0–3 μm 辐射、寿命、reward 和 gate。

需要注意：这仍然是 Python 代理里的 radiosity-style audit，不等价于 FirstOrder/MAPDL 的真实 RDSF 视因子矩阵。最终可信值仍以复制到候选目录里的 FirstOrder/RDSF/ANSYS 结果为准。

---

## 现在还不能夸大的地方

必须区分“增强代理优化结果”和“最终比赛可信结果”。当前脚本已经比快速版更完善，但不能直接宣称已经高精度预测真实温度、真实视因子和真实寿命。

当前限制：

- STL 仍是概念网格，管和 pad 可能是重叠闭合壳体，尚未做严格 boolean union。
- 自遮挡已从固定 visibility 升级为 radiosity-style escape audit，但仍不是真实 MAPDL RDSF 视因子矩阵。
- 温度仍是电热辐射平衡代理，不是完整三维有限元稳态/瞬态。
- 寿命仍是钨蒸发代理，不是经过真实温度场和局部几何厚度完全校准的寿命。
- 当前 RL 是参数化 open-cage RL，不是任意体素拓扑自由搜索。

所以对外表述应写成：当前脚本给出了经过 PPO、全分辨率复评、非局部 clearance 审计、radiosity-style escape audit 和保守 stress audit 的候选；最终还需要 FirstOrder/RDSF/ANSYS 校核后再定稿。

---

## 后续建议

1. 先固定当前 [`rl_fourier_open_cage_emitter.py`](rl_fourier_open_cage_emitter.py) 为 3D 主入口，不再恢复旧测试脚本。
2. 用默认 4096 step 重跑，得到新的 [`rl_fourier_open_cage_summary.json`](outputs_3d/fourier_open_cage/rl_open_cage/rl_fourier_open_cage_summary.json)。
3. 用 [`final_design.stl`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/final_design.stl) 和 [`fourier_open_cage_rl_best_preview.svg`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/fourier_open_cage_rl_best_preview.svg) 做几何展示。
4. 用 [`rl_fourier_open_cage_training_log.csv`](outputs_3d/fourier_open_cage/rl_open_cage/rl_fourier_open_cage_training_log.csv) 解释自动迭代过程。
5. 用 [`candidate_pool_manifest.json`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/candidate_pool_manifest.json) 解释不是只挑一个偶然结果，而是从候选池里按 gate、score、diversity、full-resolution rerank、radiosity-style audit 和 stress audit 选 top-k。
6. 下一步优先跑 FirstOrder/RDSF/ANSYS，对 [`best_rl/`](outputs_3d/fourier_open_cage/rl_open_cage/best_rl/) 和 [`candidate_pool/`](outputs_3d/fourier_open_cage/rl_open_cage/candidate_pool/) 中的候选回填真实温度、辐射和寿命。
7. 如果高保真结果显示温度偏差或寿命偏差，再把校准倍率回写到代理模型，重新跑 PPO。

当前 README 的一句话总结：从圆柱出发，先用一维 Fourier 发现 neck 问题，再用 2.5 mm 包络内三维路线发现 packing/visibility 瓶颈，随后在规则澄清后外扩为连续 Fourier open-cage，最后用 PPO 在这个可解释构型族内自动迭代参数，并用全分辨率复评、非局部 clearance 审计、radiosity-style escape audit 和保守 stress audit 把候选筛得更稳。

---

## 2026-05-05 对话衔接补充：open-cage 的 RDSF、0–3 μm 辐射与下一阶段任务

本节记录最近一次围绕 [`FirstOrderLifeProxy.py`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/FirstOrderLifeProxy.py) 的 RDSF/实际辐射复核对话，目的是让下一段新对话可以无缝接上，不重复排查已经完成的内容。

### 1. 用户当前真实关切

用户担心：当前 open-cage 最优候选如果只依赖 sidecar 功率和线性化/自由空间辐射后处理，可能不够可信；希望确认能否继续用真实 MAPDL RDSF 做实际辐射，而不是只做低面数 smoke test。用户后续明确提出：短期 RDSF 精度阶梯与中期 Python centerline ray-tracing escape-factor 探针要作为第一步按顺序做，长期线管网络模型作为第二步。

当前不要继续跑新计算；先整理文档，供下一段新对话接续。

### 2. 已经完成的代码和求解状态

活跃校核脚本是 [`FirstOrderLifeProxy.py`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/FirstOrderLifeProxy.py)。该脚本已经新增并调通了粗化全侧壁 RDSF 全功率复核模式，关键环境变量是：

```cmd
FIRSTORDER_OPEN_CAGE_COARSE_FULL_RDSF_VALIDATE=1
FIRSTORDER_OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_UM=<粗化间距>
FIRSTORDER_OPEN_CAGE_RDSF_MAX_NODES=<节点上限>
FIRSTORDER_RADIOSITY_HEMI=<HEMI>
PYTHONIOENCODING=utf-8
```

已修复的问题包括：

1. 粗化全侧壁 RDSF 不再通过破坏水密性的三角面抽样实现，而是在 union-SDF 采样阶段直接降低表面分辨率。
2. 粗 SDF 网格可能没有节点正好落在端面切片内，已增加两端电极近端薄层兜底接触节点选择。
3. 粗化全侧壁全功率模式下，HGEN 体积不再用偏小的粗 SDF 实体体积，而改用 sidecar 解析体积，避免全功率体热源虚高。
4. open-cage union-SDF 会熔并近邻管段，因此 FE 电场路径仍关闭，功率来自 sidecar 串联电阻/功率热源。
5. RDSF 验证模式默认用 thermal-only SOLID70，避免 SOLID227 VOLT 自由度在熔并网格/全零电压下产生 small-pivot 干扰。

### 3. 0.6 mm 粗化 RDSF 尝试结论

曾尝试 `0.6 mm` SDF 粗化全侧壁 RDSF：

- 表面三角面约 `11468`。
- device RDSF records 约 `11462`。
- 节点约 `6422`。
- 完整 sidecar 功率 `1368.629 W`。
- MAPDL 到达 ramp `SOLVE` 后长时间没有 monitor substep 进展，ANSYS CPU 持续占用，推断卡在视角因子/辐射矩阵构建或前处理阶段。

该运行已被终止。结论：`0.6 mm` 对当前 MAPDL/RDSF 路径过重，不能作为常规复核设置。

### 4. 1.0 mm 粗化全侧壁 RDSF 已完成

随后改用 `1.0 mm` SDF 粗化、`HEMI=2`、更低节点/面数的全侧壁 RDSF 完成求解。结果文件是 [`first_order_life_proxy.txt`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/first_order_life_proxy.txt)，stdout 是 [`coarse_full_rdsf_1p0mm_stdout.txt`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/coarse_full_rdsf_1p0mm_stdout.txt)。核心结果：

| 项目 | 结果 |
|---|---:|
| SDF 粗化间距 | `1.0 mm` |
| 表面三角面数 | `2432` |
| RDSF 求解三角面数 | `2408` |
| 节点数 | `1372` |
| 单元数 | `1968` |
| 输入/sidecar 解析体积 | `2.945243e-07 m³` |
| 粗 SDF 实体体积 | `4.800136e-08 m³` |
| sidecar 目标功率 | `1368.629 W` |
| HGEN 使用体积 | sidecar 解析体积 |
| 最高温度 | `2150.505 ℃` |
| 侧壁最高温 | `2150.505 ℃` |
| 侧壁平均温度 | `1899.386 ℃` |
| 侧壁温差 | `1391.315 ℃` |
| hold 稳态平台 | `quasi_steady` |
| hold 末段 Tmax slope | `7.454e-06 ℃/s` |
| view-factor zero-row warnings | `0` |
| radiosity diverging raw/recovered/unrecovered | `1 / 1 / 0` |
| 低 RDSF 抽样面验证 | `0` |
| 低 RDSF hold 跳过 | `0` |
| 总耗时 | `973.19 s` |

该结果证明：粗化全侧壁全功率 RDSF 可以跑通，并且粗化温度场没有数值爆炸；但它不能直接作为真实最终温度。

### 5. 对 `213.28 W` 0–3 μm 自由辐射诊断的解释

关联校核脚本路径：[`FirstOrderLifeProxy.py`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/FirstOrderLifeProxy.py)；对应结果文档路径：[`first_order_life_proxy.txt`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/first_order_life_proxy.txt)。

[`first_order_life_proxy.txt`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/first_order_life_proxy.txt) 中的 `0_3um自由辐射对比功率W` 为 `213.2766 W`。这不是严格 MAPDL RDSF 净外逃光功率，而是：

> 当前粗化 RDSF 温度场 + 自由空间侧壁辐射公式的后处理诊断值。

按当前数值：

- 输入功率 `P_elec = 1368.629 W`。
- 自由空间总辐射诊断 `P_rad_free_diag = 236.191 W`。
- 自由空间 `0–3 μm` 诊断 `P_0_3 = 213.277 W`。
- `P_0_3 / P_elec = 15.58%`。
- `P_rad_free_diag / P_elec = 17.26%`。
- `P_0_3 / P_rad_free_diag = 90.30%`。

所以“`0–3 μm` 只占输入功率百分之十几”在当前后处理口径下是对的；但不能把 `213 W` 当作真实最终实验等效光功率。它的真实可信边界是：波段占比趋势可信、数量级有参考价值，但绝对值需要先解决净外逃辐射功率闭合。

`0–3 μm` 占总辐射约 `90%` 并不异常，因为当前温度约 `2150 ℃ = 2424 K`，黑体峰值波长约 `1.2 μm`，主要热辐射集中在近红外。

### 6. 对 `2150 ℃` 最高温的解释

用户追问 `2150 ℃` 是否合理。结论是：

- 作为“当前 `1.0 mm` 粗化 RDSF 数值求解返回的温度”，它是合理的；monitor 显示 ramp/hold 都正常推进，hold 末段也达到 quasi-steady。
- 作为“真实 `1368.6 W` 输入下的完整稳态最高温”，它偏乐观，不能直接相信。

能量守恒检查如下：假设输入功率 `1368.63 W` 主要靠外表面辐射散热，当前等效辐射面积约 `4.99e-4 m²`，发射率取约 `0.309`。如果所有功率都靠该面积自由辐射掉，闭合温度约 `3264 ℃`；而 `2150 ℃` 时同口径自由辐射只有约 `302 W`，只占输入功率约 `22%`。要让 `2150 ℃` 真正稳态闭合，需要有效辐射面积或其它散热通道约扩大 `4.5` 倍。

因此当前最保守判断：

> `2150 ℃` 可以证明粗化 RDSF 求解没有发散，但不能证明真实 open-cage 在 `1368 W` 下安全低于 `3000 ℃`。真实温度大概率高于 `2150 ℃`，若没有额外散热/更大外逃面积，甚至可能接近或超过 `3000 ℃`。

报告内部也明确标出：

- `稳态能量闭合状态 = failed`。
- `radiosity净热流直接提取可用 = 0`。
- `P_elec = 1368.629 W`。
- `P_rad_free_diag = 236.191 W`。
- 内部可信值阻断原因包含能量闭合 failed。

### 7. 当前方法边界和下一步技术判断

MAPDL RDSF 可以继续使用，但定位应是“少量高保真/半高保真校准点”，不是 open-cage 优化主循环。原因：

1. RDSF view-factor/radiosity 成本随面数快速上升，`0.6 mm` 级已经在当前环境不可承受。
2. 当前 open-cage 概念 STL 是重叠闭合管/电极壳，不能直接体网格化；`FirstOrderLifeProxy.py` 用 centerline union-SDF 兜底，但 union-SDF 会熔并近邻管段，电学和局部导热都不再完全等价于真实细管网络。
3. 真实 open-cage 更像连续细管网络，应优先用中心线/管半径来表达电阻、导热和辐射外逃，而不是把它强行变成粗 SDF 实体。

因此下一段工作应分两步：

- 第一步：短期只选一个合理 RDSF 精度阶梯值做补充校验，例如优先 `0.85 mm`，不要同时扫 `0.85 mm` 和 `0.75 mm`；然后做中期 Python centerline ray-tracing escape-factor 探针，用真实中心线和管半径估算每段外逃比例/自遮挡。
- 第二步：长期把 open-cage 作为线管网络来建模，中心线电阻/导热 + ray-tracing 或 view-factor 辐射矩阵，替代 union-SDF 体网格作为主可信模型。

### 8. 下一段新对话开始时建议立即做的事

下一段新对话不要先改主优化逻辑，建议按顺序：

1. 在 [`FirstOrderLifeProxy.py`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/FirstOrderLifeProxy.py) 当前粗化全侧壁 RDSF 模式基础上，选一个合理精度点，例如 `FIRSTORDER_OPEN_CAGE_COARSE_FULL_RDSF_SDF_SPACING_UM=850`，配合较低 `HEMI` 和节点上限，做一次补充 RDSF 阶梯检验。
2. 若 `0.85 mm` 面数/节点数过大或 MAPDL 卡住，就停止，不再强行追求 `0.75 mm`。
3. 新增一个 Python centerline ray-tracing escape-factor 探针，输入 [`fourier_open_cage_rl_best_centerline.csv`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/fourier_open_cage_rl_best_centerline.csv) 和 [`fourier_open_cage_rl_best_metrics.json`](outputs_3d/fourier_open_cage/rl_radiosity_smoke/best_rl/fourier_open_cage_rl_best_metrics.json)，用真实管半径、分段中心点、切向和随机半球射线估算外逃比例、自遮挡比例和分段 escape factor。
4. 用 ray-tracing escape factor 反推更可信的净外逃辐射功率和 `0–3 μm` 输出比例，并与 `1.0 mm` RDSF 结果对照。
5. 只有在第一步完成后，再进入第二步长期线管网络热电辐射模型。

{“短期继续做 0.85 mm、0.75 mm 两个 RDSF 精度阶梯点；中期实现 Python centerline ray-tracing escape-factor 探针，用真实 centerline + 管半径估算每段外逃比例；长期把 open-cage 当成线管网络，中心线导热/电阻 + ray-tracing/view-factor 辐射矩阵，这会比 union-SDF 体网格更真实，也更快。”这个分两步做吧，长期的作为第二步，第一步：短期的建议选一个合理值检验就行，中期的正常做，二者都在第一步做，按顺序做}
