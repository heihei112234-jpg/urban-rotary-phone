# v1.8 安全电压 RL 候选结构交接说明

## 定位
- 本包是 RL 代理模型生成的候选结构包，不是正式比赛最终结果。
- v1.8+ 当前采用傅里叶轴对称半径参数化（动作 A1..A2，默认 A1/A2；B 由体积守恒解析给出，A2 同时受 A1 相对限幅和独立小幅探索上限约束），奖励与观测按赛事规则重整：V<=100V、Tmax<3000℃、Tmax 尽量接近 2950±45℃。
- 代码内部导出二维 r-z SDF/占据网格及一维温度场、蒸发/寿命场、0-3μm 辐射通量场、J 密度场代理，便于解释智能体在哪里热、哪里蒸发强、哪里辐射贡献大。
- ANSYS/FirstOrder 队友必须针对本包中的最终候选结构重新求解，不能把训练内代理预测当作最终校核结果。

## 几何文件
- final_design.stl：由傅里叶半径 profile 旋转生成的连续实心轴对称外轮廓；若 final_export_gate 未通过，则不会覆盖旧 final_design.*。
- final_radii.csv：最终导出的 48 个轴向等效半径控制点，单位 mm；若门槛未通过则改写 rejected_candidate_radii.csv。
- final_design.step：fallback_profile_step_written；该文件不是正式 B-Rep STEP；需安装 cadquery/freecad 后重导出，或直接使用 STL。

## 重新求解要求
- RL 代理复评工况：自动搜索安全电压；目标最高温约 2950℃，并强制 applied_voltage_v <= 100 V、max_temp_c < 3000℃。
- 训练阶段 0V 中的 0 表示按温度目标自动选 V；输出 metrics 中的 applied_voltage_v 只作为约束下的代理工作点，不作为优化目标。
- 材料：纯钨。
- 初始坯料约束：直径 5 mm、高度 15 mm、材料体积守恒。
- 需要输出温度场、应力场、一阶寿命、生命周期平均总功率、0-3μm 有效辐射功率、原始表面积、有效可见辐射面积、可见面积效率、辐射可见效率、面积有效性、隐藏面积增长、温度均匀度、TG_max、J_max 和能量闭合检查。

## 请回填的标准文件
- ansys_result_summary.json
- temperature_distribution.csv
- stress_distribution.csv

## 后续对比
- RL 侧只提供代理预测；最终报告应以 FirstOrderLifeProxy/ANSYS 对本候选结构的校核结果为准。
