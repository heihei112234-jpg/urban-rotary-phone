# v1.8 赛事规则安全电压设计说明

## v1.8 设计思路
- 保留纯钨、直径 5mm、高度 15mm、V<=100V、体积守恒、温度 <3000℃、life_ratio >=0.30 等硬约束。
- 训练采用 auto；auto 表示按 Tmax≈2950℃ 自动搜索安全工作电压，焦耳热严格按 P=V^2/R 计算；电压只作为安全工况，不作为奖励目标。
- 奖励和观测加入 FirstOrderLifeProxy 关键输出：温度场、蒸发/寿命、生命周期平均总功率、生命周期平均0-3μm辐射、0-3μm 有效辐射、有效可见辐射面积、面积有效性/自遮挡、温度均匀度、TG_max 和 J_max。
- 使用多 seed PPO + VecNormalize 归一化观测和奖励，降低 value loss 与 explained_variance≈0 风险。
- 新增 field_temperature_rz.csv/png、field_radiation_rz.csv/png、field_evaporation_rz.csv/png。
- 新增 80 个候选的多样化候选池导出：按代理分数排序，同时用半径L2、最小半径位置、面积有效性和温度均匀性去重，供 FirstOrder 批量重排序；最终候选选择也会重评这些池内结构。
- 残差代理按样本量分阶段：少于20个 FirstOrder 样本只重排序，20-80个样本只用 Ridge/RandomForest/GradientBoosting 等简单模型，达到100个以上再考虑小 MLP/XGBoost-like 模型。
- 搜索空间改为傅里叶轴对称半径参数化：默认开放 A1/A2；A1 连续映射避免大面积原地死区，A2 有 0.06 mm 独立探索上限；将 fourier_order 提高到 3 后自动开放 A3，且高阶幅值受 A1 的 0.3 倍约束并受曲率惩罚；旧 48+16 规律结构动作族在该模式下关闭。
- 最终候选按 auto safe voltage 重新评价；只有 radiation_ratio>=1.002、lifecycle_radiation_ratio>=1，且温度/寿命/体积/J/TG/冷面积/隐藏面积约束通过时才覆盖 final_design.*，否则只导出 rejected_candidate_* 诊断文件。

## 需要修改的关键函数
- Config：设置 V<=100V、安全电压搜索、Tmax≈2950℃、life_ratio评分阈值和TG/J/温度均匀性惩罚尺度。
- VoxelThermalTopologyEnv._get_obs：状态空间扩展为 9×48 局部场 + 20 个全局指标。
- VoxelThermalTopologyEnv.resolve_operating_point：对每个候选几何搜索安全工作电压。
- VoxelThermalTopologyEnv.compute_temperature_field_v2：输出温度场、生命周期平均总功率、TG_max、J_avg/J_max 和能量闭合残差。
- VoxelThermalTopologyEnv.decode_action / decode_fourier_coefficients / fourier_profile_from_coefficients：把 PPO 动作映射为傅里叶半径系数，并用解析 B 保证等体积；旧 structured_feature_profile 仅保留为非傅里叶兼容分支。
- VoxelThermalTopologyEnv.compute_topology_reward：以Tmax≈2950℃约束下的0-3μm净辐射、生命周期平均0-3μm辐射、寿命为主要正目标，以蒸发、温度均匀度、TG_max、J非均匀、能量不闭合、自遮挡、冷面积和隐藏面积过多为惩罚项。
- final_export_gate_status / design_selection_score / select_final_candidate_from_full_pool：把寿命、温度、J/TG、体积作为约束，把超过圆柱的0-3μm辐射和生命周期0-3μm辐射作为最终导出门槛，并在所有 seed candidate_pool 中全局重评选择。
- load_ansys_reference/save_candidate_manifest/write_comparison_report：读取并报告 FirstOrderLifeProxy 的成熟输出指标。

## 指标对齐表
| 指标 | FirstOrderLifeProxy 输出 | RL 代理使用位置 |
|---|---|---|
| 温度场 | temperature_distribution.csv / 统计文件 | obs、reward、field_temperature_rz |
| 蒸发/寿命 | 一阶预测寿命h、极限蒸发率 | obs、reward、life_ratio |
| 生命周期平均总功率 | lifecycle/electric power | obs、reward、performance_report |
| 生命周期平均0-3μm辐射 | 由0-3μm功率与EOL功率估算 | obs、reward、selection score |
| 0-3μm 有效辐射 | 0_3um自由辐射对比功率W | obs、reward、selection score |
| 有效可见辐射面积/面积有效性 | surface mesh area、view factor/visibility diagnostics | obs、reward、selection score、performance_report |
| 温度均匀度 | sigma_T_surface_C | obs、reward penalty |
| TG_max | 真实最大温度梯度TG_max_K_m | obs、reward penalty |
| J_max | 重构最大电流密度J_max_A_m2 | obs、reward penalty |

## ANSYS 级二维/三维场说明
v1.8 可以加入二维 r-z 代理物理场导出，但不能仅靠当前轻量 Python 环境生成真正 ANSYS 级有限元温度场、辐射场、蒸发场。真正 ANSYS 级场需要调用 ANSYS Mechanical/MAPDL/Fluent 等求解器、真实网格、材料温变参数、边界条件和辐射模型。v1.8 已预留回填与校准接口，后续可接 PyMAPDL 或 Workbench batch 实现真实有限元闭环。

## 当前 v1.8 默认配置
- total_timesteps: 20000
- seeds: (42,)
- voltage_curriculum: (0.0,)
- final_eval_voltage_v: 0.0 (<=0 means auto safe voltage)
- target_max_temp_c: 2950.0
- max_temp_c: 3000.0
- PPO: n_steps=1024, batch_size=256, learning_rate=0.0002, gae_lambda=0.94, clip_range=0.18
