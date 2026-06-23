from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph


DOCX_PATH = Path("综述.docx")


NEW_BLOCK = [
    {
        "style": "heading",
        "text": "1.4.3 针对不足可借鉴的文献思路",
    },
    {
        "red": True,
        "text": (
            "这一节建议继续围绕 1.4.2 的不足展开，但要把预测代理升级的主次再写清楚：近期不宜直接承诺大规模神经网络算子，"
            "更稳的是把一阶/中保真代理升级成“二阶多保真残差校准代理”；神经网络算子、GNN 和训练集建设属于代理层的中长期方向，"
            "用于在锚点数据积累后进一步做场级预测。对应关系也要明确：代理层负责预测和误差边界，RL/搜索层负责候选生成和策略更新。"
        ),
    },
    {
        "text": (
            "针对代理层，近期最可执行的升级不是一步跳到 FNO/DeepONet，而是先做二阶残差代理。第一层仍保留现有 FirstOrder、"
            "ray escape、line-network、radiosity-style audit 和 sidecar 寿命估计，用它们输出温度、辐射、寿命、遮挡、间隙、电连续性和热路径等快速特征；"
            "第二层用少量 FirstOrder/RDSF/MAPDL 或等价高保真锚点学习残差，例如最高温度修正、0-3 um 外逃辐射修正、escape/radiosity 偏差、寿命风险修正和能量闭合风险。"
            "这样既承认当前锚点少、完整 RDSF/radiosity 贵，也能让代理从“给一个分数”升级为“给预测值、偏差方向、可信等级和是否需要补锚点的判断”。"
        ),
    },
    {
        "text": (
            "文献上，S2-02 的多保真拓扑设计应作为二阶残差代理的核心支撑，因为它强调低保真覆盖设计空间、高保真样本校正偏差、"
            "再把校正结果回写到候选生成。S1-34 的 DeepONet-UQ、S1-23 的小样本辐射数据增强、S2-23 等工程热管理代理则支撑不确定性、"
            "小样本校准和主动采样。若锚点数量仍只有少量到几十个，方法上优先考虑高斯过程、随机森林、梯度提升树、分位数回归、集成模型或简单残差 MLP，"
            "而不是直接训练数据饥饿的大型场级神经算子。"
        ),
    },
    {
        "text": (
            "针对辐射边界，应借 S2-03、S2-04、S2-05、S2-06 和 S3-11 至 S3-13，把“辐射边界随结构变化”写成二阶代理需要校准的关键残差。"
            "当前 RDSF/radiosity 不能完全放进每轮 RL，是因为复杂 open-cage 表面会带来几万甚至更多分片、视因子零行风险、收敛诊断和能量闭合问题。"
            "合理路线不是把简化 ray escape 写成真值，而是建立“快速可见性/外逃因子 -> radiosity-style 或低分辨率 RDSF 锚点 -> 代表候选高保真热-辐射复核”的三层边界，"
            "并让二阶残差代理专门学习简化边界与锚点边界之间的偏差。"
        ),
    },
    {
        "text": (
            "针对 RL/搜索层，应借 S1-01 至 S1-14 的代理辅助 RL 近邻，但写法要比“直接上 PPO”更稳。"
            "代理训练集、神经网络算子和残差校准都属于代理层；PPO、CEM、贝叶斯优化、Pareto 排序和 constrained policy optimization 才属于搜索层。"
            "对应到当前代码，近期更适合把 RL 定位成候选池生成器，与 CEM、贝叶斯优化、局部扰动和人工可信种子并行使用；"
            "RL 调用二阶代理得到快速评分和可信度，二阶代理根据高不确定或高收益候选反过来触发锚点补样。等锚点数量和残差统计稳定后，再讨论自动高保真回写闭环。"
        ),
    },
    {
        "text": (
            "针对拓扑层，应延续你认可的结构判断：单外螺旋是有解释力的候选，但下一阶段要用 centerline graph grammar 扩展，而不是无限放大自由体素。"
            "S1-09、S1-35 至 S1-37 可支撑图代理和可见关系建模；S1-42 至 S1-44 可支撑热路径解释、分支导热路径和节点-边 Pareto 搜索；"
            "S3-19 至 S3-22、S3-26、S3-40 至 S3-43 可作为多材料、层级结构和非传统瞬态热场设计的远期依据。"
            "具体结构可以从变 pitch、变半径、双股/反向双螺旋、少量支撑、局部开窗和分支热路径开始，但每一步都必须同步检查电连续性、最小间隙、"
            "自交、体积守恒、外逃可见性和制造约束。若结构走向中心线图，后续图神经代理会比规则网格 FNO 更自然。"
        ),
    },
    {
        "text": (
            "针对时域寿命层，应借 S3-01 至 S3-10、S3-14 至 S3-18 和 PX 系列，把当前“最终退化曲线/锚点代理”逐步前移到搜索中。"
            "但短期不能写成已经完成 all-at-once space-time TO；更可执行的写法是：先用稳态代理筛选，再用短时间窗、稀疏时间节点、降阶模型或代表候选退化曲线"
            "估计峰值温度、超温时间、局部蒸发速率和 20% 特征尺度退缩裕度，最后把这些风险作为 Pareto 排序或硬约束门控。"
            "这些时域指标也可以进入二阶残差代理，作为寿命风险修正项，而不是一开始就训练完整时域神经算子。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.4 重新组合后的端到端可行方案",
    },
    {
        "red": True,
        "text": (
            "下面的方案仍然是多条可以独立从头执行到尾的路线，不再写成 A 到 E 逐步叠加。为了条理更清楚，"
            "每条路线开头先给出关键词，并标明它主要从代理层、RL/搜索层、拓扑层或时域寿命层切入；"
            "其中“二阶多保真残差校准代理”应作为近期预测升级主线，“场级神经算子/GNN 主动采样”作为数据积累后的长期升级。"
        ),
    },
    {
        "text": (
            "二阶多保真残差代理路线。关键词：二阶代理、残差校准、多保真锚点、RDSF/radiosity 锚点、不确定性量化、主动补样。"
            "该方案从代理层切入，第一步整理现有 Fourier、open-cage、外螺旋和失败细颈样本，建立结构化候选库；第二步用 FirstOrder、ray escape、"
            "line-network、radiosity-style audit 和 sidecar 寿命估计输出一阶特征；第三步用少量 FirstOrder/RDSF/MAPDL 锚点学习一阶预测到锚点结果的残差；"
            "第四步让残差代理输出温度修正、辐射修正、寿命风险修正、辐射边界偏差和可信等级；第五步把高收益高不确定或代理分歧大的候选送去补锚点，再回写更新模型。"
            "这一路线最适合当前阶段，因为它不要求大训练集，也不把昂贵 RDSF/radiosity 塞进每个 RL 动作。文献对应 S2-02、S1-34、S1-23、S2-23 和 S1-07；"
            "短期产出可以是残差校准表、可信度分级、候选重排序和锚点补样策略。"
        ),
    },
    {
        "text": (
            "辐射边界校准路线。关键词：设计相关辐射边界、ray escape、self-shadow、net-radiation TO、RDSF 低/高分辨率锚点、边界残差。"
            "该方案从辐射物理切入，先生成外螺旋、开笼、双股、局部开窗和稀疏支撑等候选；再把可见性、zero-row risk、ray blocked fraction、"
            "escape factor、self-shadow loss 和 energy balance residual 放到第一层约束；随后用 FirstOrder/line-network 检查温度、电热路径和局部热点；"
            "最后对代表结构做 RDSF/radiosity 或等价热-辐射锚点，校准简化外逃因子与真实净热流之间的偏差。"
            "这一路线可以与二阶残差代理合并：专门把“简化辐射边界 -> 锚点辐射边界”的误差作为残差学习对象。文献对应 S1-15 至 S1-24、S2-03 至 S2-06、S3-11 至 S3-13。"
        ),
    },
    {
        "text": (
            "RL 候选池搜索路线。关键词：PPO 候选生成、CEM/贝叶斯优化、Pareto 排序、约束 RL、代理可信度门控、异步锚点回填。"
            "该方案从搜索层切入，不把 PPO 当成唯一答案，而是让 PPO、CEM、贝叶斯优化、局部扰动和 trusted seed 共同生成候选池。"
            "每轮先用体积、外径、间隙、电连续性、温度上限和最小寿命做代理门控；再用二阶残差代理给出校准后的温度、辐射、寿命和可信度；"
            "然后把少量代表候选交给 FirstOrder/RDSF/MAPDL 锚点复核；最后将锚点结果作为下一轮采样权重、奖励惩罚和残差更新。"
            "这一路线把 RL 和代理的职责分开：RL 负责提出候选，代理负责预测与不确定性，高保真锚点负责裁判。文献对应 S1-01 至 S1-14、S1-38 至 S1-46。"
        ),
    },
    {
        "text": (
            "中心线图语法拓扑路线。关键词：centerline graph grammar、双股/多股螺旋、分支热路径、图代理、制造约束。"
            "该方案从拓扑层切入，先把单外螺旋抽象成中心线图：节点表示电极、分叉、支撑、热岛或开窗位置，边表示导电/导热路径、半径、曲率、pitch、"
            "可见关系和最小间隙。候选可以由语法规则、局部重连、CEM 或 RL 动作生成；每个候选先通过自交、体积、最小半径、间隙和电连续性检查，"
            "再进入 FirstOrder/ray/line-network/RDSF 审计，最后用锚点校准新增结构族是否真的优于单外螺旋。"
            "若后续结构以中心线和分支网络为主，图残差代理或 MeshGraphNets 会比普通规则网格神经算子更贴合。文献对应 S1-09、S1-35 至 S1-37、S1-42 至 S1-44、S3-19 至 S3-22 和 S3-40 至 S3-43。"
        ),
    },
    {
        "text": (
            "轻量时域寿命路线。关键词：固定电压退化、sidecar 锚点、space-time 热拓扑优化、TTDE、峰值温度/超温时间、蒸发退缩、寿命残差。"
            "该方案从寿命层切入，先承认当前最终外螺旋寿命主要是 sidecar/MAPDL-anchor 代理曲线，不把它写成完整真实退化；"
            "然后把寿命信息前移：候选初筛仍用稳态代理和辐射收益，第二层加入峰值温度、超温时间、局部蒸发速率、20% 特征尺度退缩裕度和寿命下限，"
            "第三层只对代表候选跑短时间窗、稀疏时间节点或降阶退化复核，最后对少量结构生成完整退化曲线。"
            "短期可把这些指标作为二阶残差代理的寿命风险输入；长期再考虑严格 space-time TO 或时域神经算子。文献对应 S3-01 至 S3-10、S3-14 至 S3-18 和 PX-01 至 PX-10。"
        ),
    },
    {
        "text": (
            "场级神经算子/GNN 主动采样路线。关键词：FNO/DeepONet/XFNO、MeshGraphNets、场级代理、主动采样、多保真训练集。"
            "该方案从长期代理升级切入，前提是已经积累了比较系统的训练集，包括候选几何、一阶代理温度场、辐射审计量、line-network 指标、"
            "FirstOrder/RDSF/MAPDL 锚点和失败原因。然后再训练 FNO、DeepONet、XFNO、MeshGraphNets 或 graph neural operator，"
            "输出温度场、热流场、遮挡/外逃场、蒸发风险场和不确定性；搜索时优先补充高收益高不确定、代理分歧大或频繁被策略访问的候选锚点。"
            "这一路线精度潜力最高，但它依赖训练集规模和锚点质量，因此更适合作为中长期研究路线，而不是当前预测升级的第一承诺。文献对应 S1-05、S1-06、S1-08、S1-34 至 S1-37、S2-01 和 S2-07 至 S2-23。"
        ),
    },
    {
        "red": True,
        "text": (
            "综合建议是：近期若要升级预测代理，优先选择“二阶多保真残差代理路线”，并把它和“RL 候选池搜索路线”结合成最稳的论文主线；"
            "“辐射边界校准路线”和“轻量时域寿命路线”作为物理特色强化；“中心线图语法拓扑路线”和“场级神经算子/GNN 主动采样路线”作为长期拓展。"
            "这样写的好处是层级清楚：训练集、神经网络算子、残差校准和主动采样属于代理层；PPO/CEM/贝叶斯优化、reward 和候选池属于 RL/搜索层；"
            "当前成果仍定位为工程闭环雏形和关键候选验证，不能夸大为已经完成成熟自动化高保真代理-RL拓扑优化系统。"
        ),
    },
    {
        "style": "heading",
        "text": "二、调整后思路②：一阶/中保真代理模型升级",
    },
    {
        "red": True,
        "text": (
            "调整后的思路②应从“一阶/中保真代理升级”进一步收束为“二阶多保真残差校准代理优先，场级神经算子/GNN 后续升级”。"
            "它不是另起炉灶替代当前 FirstOrderLifeProxy，也不是马上训练大规模神经网络算子，而是先把已有温度、辐射、蒸发、遮挡、逃逸、"
            "局部热点、热路径近似、RDSF/radiosity 诊断和少量锚点统一成可校准的数据层，用二阶残差模型给出误差修正、可信度和补锚点建议。"
            "待训练集扩充后，再升级为场级代理或中心线图代理。"
        ),
    },
    {
        "style": "heading",
        "text": "2.1 近期主线：二阶多保真残差校准代理",
    },
    {
        "text": (
            "近期最适合的预测升级，是把现有一阶/中保真评价层变成二阶残差代理。输入包括几何参数、中心线/外螺旋特征、FirstOrder 温度和寿命指标、"
            "ray escape、line-network、radiosity-style audit、能量闭合残差、间隙/体积/电连续性等；输出不是单一 life score，"
            "而是相对高保真锚点的温度残差、辐射残差、寿命残差、辐射边界残差和可信等级。这样能直接服务思路①：RL 或 CEM 仍负责提出候选，"
            "二阶代理负责快速校准排序，高保真锚点负责少量裁判。"
        ),
    },
    {
        "text": (
            "S2-02《Data-driven multifidelity topology design using a deep generative model》是这一小节的核心文献。它承认低保真模型会错，"
            "因此用低保真采样覆盖空间、用高保真校正筛选，再把校正结果迭代回设计生成。当前项目也应这样定位：一阶代理负责快速覆盖，中保真 ray/line-network/RDSF "
            "负责审计遮挡和辐射边界，高保真 MAPDL 或等价热-辐射仿真负责校正关键候选，二阶残差代理负责把这些校正变成可复用的排序规则。"
        ),
    },
    {
        "text": (
            "S1-34《Deep operator learning-based surrogate models with uncertainty quantification for optimizing internal cooling channel rib profiles》"
            "补充代理不确定性思想：代理不应只输出预测值，也应输出置信度或风险等级，避免优化器钻代理漏洞。对于当前样本规模，"
            "可以优先考虑高斯过程、随机森林、梯度提升树、分位数回归、集成模型或轻量残差 MLP；等锚点数量增加后，再把这些模型升级为 DeepONet、FNO 或图神经代理。"
        ),
    },
    {
        "style": "heading",
        "text": "2.2 中长期升级：训练集、神经算子和图代理",
    },
    {
        "text": (
            "S2-01《Method for predicting conductive heat transfer topologies based on Fourier neural operator》仍是场级代理升级的重要参考。"
            "它用 FNO 学习不同材料分布、边界和热源条件下的导热温度场，再接入 SIMP 拓扑优化。对当前项目而言，它启发我们不要把候选结构压成一个标量寿命分数，"
            "而要在训练集足够后保留温度场、辐射场、蒸发风险场、遮挡/逃逸场和局部可信度图。"
        ),
    },
    {
        "text": (
            "S2-15 DeepONet、S2-16 FNO、S2-17 D-FNO 和 S2-18 XFNO 构成神经算子方法库：DeepONet 适合学习参数到场函数的算子映射，"
            "FNO 适合规则网格 PDE 场预测，D-FNO 面向大规模问题分解，XFNO 适合一般几何。若后续结构仍以规则体素或 SDF 表示，可优先考虑 FNO/XFNO；"
            "若结构走向中心线、线管网络、开笼和分支，MeshGraphNets、graph neural operator 或 physics-informed GNN 会更自然。"
            "因此，神经网络算子和训练集应归入代理模型层，而不是 RL 本体；RL 只是调用代理并产生新候选样本。"
        ),
    },
    {
        "style": "heading",
        "text": "2.3 辐射边界与复杂几何代理：遮挡和外逃不是后处理小项",
    },
    {
        "red": True,
        "text": (
            "S2-03《Design of radiative enclosures by using topology optimization》和 S2-04《Topology optimization for coupled thermomechanical problems with approximated thermal radiation boundary conditions depending on design variables》"
            "应作为辐射代理小节的核心。它们说明辐射边界不是固定换热系数，而是由几何、视因子、可见关系、材料分布和边界开放性共同决定。"
            "对 open-cage、外螺旋、支撑和分支结构而言，自遮挡和外逃因子会随结构变化而变化，必须进入二阶残差代理或中保真复核，而不能只作为最后展示的后处理指标。"
        ),
    },
    {
        "text": (
            "S2-05 和 S2-06 提供导热-辐射耦合数值主干：一个从异质介质离散/连续尺度建模，一个用体积惩罚处理复杂几何中的导热-辐射耦合。"
            "S1-22、S1-23、S1-24 则说明辐射传热深度代理、CWGAN 小样本数据增强和 ANN 辐射性质预测已经可行。"
            "后续可把 centerline ray tracing、RDSF/radiosity、escape factor、line-network 和锚点结果统一为训练数据，"
            "先学习残差和可信度，再逐步学习《几何/边界/热源 -> 温度/辐射/逃逸/寿命风险》的多输出场级代理。"
        ),
    },
    {
        "style": "heading",
        "text": "2.4 PINN/GNN：更适合作为残差和约束工具",
    },
    {
        "red": True,
        "text": (
            "PX-01《Physics-informed neural network based topology optimization for thin-film evaporation in hierarchical structures》和 PX-03《LT-PINN》"
            "说明 PINN 可以帮助处理蒸发、层级结构和边界聚焦问题，但不宜被写成完全替代高保真仿真的万能方法。"
            "更合理的定位是：近期用 PINN/physics-informed loss 约束二阶残差模型的局部 PDE、边界条件和材料参数一致性；"
            "中长期再让神经算子或 GNN 学场级映射，高保真锚点负责最后校准。"
        ),
    },
    {
        "text": (
            "S1-35 MeshGraphNets、S1-36 HCP-PIGN 和 S1-37 几何无关 GNN 热模型对线圈/开笼尤其重要，因为这类结构天然适合转成 centerline graph 或 mesh graph。"
            "节点可包含半径、曲率、局部遮挡、热源、电阻和边界距离，边可包含长度、导热连接、辐射可见性和电连接。"
            "短期可以把这些图特征作为二阶残差代理输入；长期再发展为真正的图神经场代理，服务思路①的 RL/候选池搜索环境。"
        ),
    },
]


def insert_before(anchor: Paragraph, text: str, style_name: str | None = None, red: bool = False) -> Paragraph:
    new_p = OxmlElement("w:p")
    anchor._p.addprevious(new_p)
    paragraph = Paragraph(new_p, anchor._parent)
    if style_name:
        paragraph.style = style_name
    run = paragraph.add_run(text)
    if red:
        run.font.color.rgb = RGBColor(255, 0, 0)
    return paragraph


def main() -> None:
    doc = Document(DOCX_PATH)
    paragraphs = doc.paragraphs

    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4.3 "))
    end = next(i for i, p in enumerate(paragraphs[start + 1 :], start + 1) if p.text.startswith("三、调整后思路③"))

    old_block = paragraphs[start:end]
    anchor = paragraphs[end]
    heading_style_name = paragraphs[start].style.name
    body_style_name = paragraphs[start + 1].style.name if start + 1 < len(paragraphs) else None

    for item in NEW_BLOCK:
        style_name = heading_style_name if item.get("style") == "heading" else body_style_name
        insert_before(anchor, item["text"], style_name=style_name, red=item.get("red", False))

    for paragraph in old_block:
        paragraph._element.getparent().remove(paragraph._element)

    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
