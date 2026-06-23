from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph


DOCX_PATH = Path("综述.docx")


NEW_BLOCK = [
    {
        "style": "heading",
        "text": "1.4.2 当前比赛成果已覆盖什么，哪里不足",
    },
    {
        "red": True,
        "text": (
            "这里建议把比赛成果的表述口径再收紧一点：当前工作不是没有代理、辐射审计、候选池和退化验证，"
            "而是已经形成“代理 + RL/候选池 + 拓扑/形状生成 + 锚点复核”的工程雏形；但它还不能写成成熟的自动多保真闭环。"
            "尤其是 RDSF/radiosity、辐射边界和固定电压退化目前更多是简化调用、诊断审计或独立脚本结果，"
            "不是每个 RL 动作或每个候选都自动进入完整高保真热-辐射-退化求解。"
        ),
    },
    {
        "text": (
            "从代理层看，代码中确实存在 FirstOrderLifeProxy、RDSF/radiosity 路径、centerline ray escape、"
            "line-network 和 radiosity-style audit 等模块，因此不能说本项目完全没有物理代理。更准确的说法是："
            "这些代理还处在分层筛选和分散诊断阶段，没有完全封装成 RL 可稳定调用的统一 surrogate environment。"
            "例如 ConstantVoltage.py 中保留了 SDF/RDSF 全真退化路径，但默认引擎已经改为 open_cage_sidecar_decay，"
            "其注释明确说明“不重新跑完整 RDSF/MAPDL”；最终 open-cage 构型报告中，RDSF 求解三角面数约为 55695，"
            "radiosity 净热流直接提取可用为 0，低 RDSF 抽样面验证也为 0。这说明完整 RDSF/radiosity 在复杂几何上计算量很重，"
            "当前结果更适合表述为“有可回接的高代价物理锚点和简化辐射审计”，而不是“已在闭环内充分自动调用”。"
        ),
    },
    {
        "text": (
            "从辐射边界看，当前工作已经把可见性、self-shadow loss、ray blocked fraction、escape factor、"
            "zero-row risk 和能量闭合残差等量纳入候选评价，这比普通稳态热评分更接近 S2-03、S2-04、S3-12、S3-13 "
            "强调的设计相关辐射边界。但这些量主要来自 ray escape、表面分片近似或 radiosity-inspired 审计，"
            "centerline_ray_escape_probe 也明确标注它只是中保真自遮挡/逃逸因子诊断，不是 MAPDL RDSF truth。"
            "因此本节应把它写成“已有辐射边界意识和简化审计”，而不是“完整解决了随几何变化的辐射边界”。"
        ),
    },
    {
        "text": (
            "从寿命与退化看，初始规则圆柱和旧 SDF/RDSF 路径更接近真实高保真链条，因为它们至少按 FirstOrder/RDSF/MAPDL "
            "口径组织了网格、辐射和固定电压求解；但最终外螺旋的退化曲线主要来自 open-cage sidecar 的定压能量平衡缩放和 "
            "Langmuir 蒸发退缩，报告中也写明该温度场可作诊断、寿命不能作为正式排序结果。也就是说，最终构型不是严格意义上的"
            "完整真实退化仿真，而是带 MAPDL/FirstOrder 口径约束的锚点代理或 sidecar 退化曲线。更重要的是，锚点数量仍不足，"
            "还不能训练稳定残差模型，也不足以证明外螺旋以外的大结构空间都能可靠泛化。"
        ),
    },
    {
        "text": (
            "从 RL 与候选池看，PPO/RL 脚本已经可以生成候选、输出代理二维场、做多样化候选池和后续 FirstOrder/ANSYS 回填接口，"
            "这与 S1-01 至 S1-14 的代理辅助 RL 拓扑/形状优化框架相近。但代码说明也很清楚：RL 输出的是候选结构包和代理预测，"
            "正式结果仍需 FirstOrderLifeProxy、ANSYS 或等价高保真工具重新求解；部分 FirstOrder 自动调用默认关闭或作为可选 handoff。"
            "所以 RL 目前更像“候选生成器 + 代理排序器 + 可手动回填接口”，尚不是成熟的策略-高保真自动闭环。"
        ),
    },
    {
        "text": (
            "从结构空间看，当前工作的有效贡献是把失败的 Fourier 细颈升阻路线，转向更可解释的长导电路径外螺旋/open-cage。"
            "这一点可以保留并强调：结构层面的判断是成立的，单层外螺旋确实展示了提高电阻、扩大外露表面、控制遮挡和延长寿命的潜力。"
            "不足也要写清楚：最终形态仍偏单一，主要围绕单层外螺旋/open-cage，尚未系统覆盖双股/多股、分支、局部支撑、开窗壳、"
            "层级热路径和节点-边图结构；因此结构优化更适合被表述为“锁定了一个可信候选族”，而不是“穷尽了拓扑空间”。"
        ),
    },
    {
        "text": (
            "综上，当前比赛成果最稳妥的定位是：已经有代理环境雏形、辐射/遮挡简化审计、PPO/候选池搜索、外螺旋候选验证和 "
            "sidecar/MAPDL-anchor 退化复核；已经初步覆盖温度、0-3 um 外逃辐射、寿命、遮挡、体积、间隙和外径约束。"
            "但不足是代理分散且未统一自动调用，RDSF/radiosity 因面数和计算量没有充分进入闭环，辐射边界仍偏近似审计，"
            "RL 尚未完善为可靠闭环，高保真锚点数量不足，时域退化还偏最终复核，结构语法也不够丰富。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.3 针对不足可借鉴的文献思路",
    },
    {
        "red": True,
        "text": (
            "这一节建议直接围绕 1.4.2 的不足展开，而不是只按文献类别平铺。逻辑可以改成五条线："
            "代理层解决“分散、简化、缺少误差边界”；辐射边界层解决“RDSF/radiosity 太贵、简化审计如何校准”；"
            "RL/搜索层解决“PPO 不完善、候选池如何高效又可靠”；拓扑层解决“单外螺旋之外如何扩展结构空间”；"
            "时域寿命层解决“最终锚点代理如何逐步前移进 reward 和筛选”。"
        ),
    },
    {
        "text": (
            "针对代理层，最可借鉴的是 S2-01、S2-02、S1-34、S1-35 至 S1-37。当前不宜一上来宣称训练大规模高精度场级代理，"
            "而应先把已有 FirstOrder、ray escape、line-network、radiosity-style audit 和少量 FirstOrder/RDSF 结果整理成分级指标："
            "policy metrics 负责 RL 快速交互，proxy metrics 负责温度、辐射和寿命快速排序，screen metrics 负责遮挡、间隙、电连续性和热路径筛查，"
            "anchor metrics 只用于少量高代价复核。S2-02 的多保真生成式拓扑设计和 S1-34 的 UQ 思路尤其重要，因为它们提醒我们："
            "代理不只要给分数，还要给不确定性、适用边界和是否需要补锚点的判断。"
        ),
    },
    {
        "text": (
            "针对辐射边界，应借 S2-03、S2-04、S2-05、S2-06 和 S3-11 至 S3-13，把“辐射边界随结构变化”写成核心缺口。"
            "当前 RDSF/radiosity 不能完全放进每轮 RL，是因为复杂 open-cage 表面会带来几万甚至更多分片、视因子零行风险、收敛诊断和能量闭合问题。"
            "合理路线不是把简化 ray escape 说成真值，而是建立三层边界：第一层用快速可见性和外逃因子筛掉明显内遮挡结构；"
            "第二层用 radiosity-style audit 或低分辨率 RDSF 锚点校准边界趋势；第三层只对代表候选做完整或更接近完整的热-辐射复核，"
            "再把偏差回写到代理惩罚和可信度标记。"
        ),
    },
    {
        "text": (
            "针对 RL/搜索层，应借 S1-01 至 S1-14 的代理辅助 RL 近邻，但写法要比“直接上 PPO”更稳。"
            "S1-01、S1-07 支撑粗筛、低保真环境和高保真回写；S1-16、S1-17、S1-38 至 S1-40 支撑热启动、半监督或物理信息策略；"
            "S1-45、S1-46 支撑 Pareto、epsilon-constraint 和 constrained policy optimization。对应到当前代码，近期更适合把 RL 定位成候选池生成器，"
            "与 CEM、贝叶斯优化、局部扰动和人工可信种子并行使用；高保真调用先做异步/手动锚点回填，等锚点数量和残差统计稳定后再谈自动闭环。"
        ),
    },
    {
        "text": (
            "针对拓扑层，应延续你认可的结构判断：单外螺旋是有解释力的候选，但下一阶段要用 centerline graph grammar 扩展，而不是无限放大自由体素。"
            "S1-09、S1-35 至 S1-37 可支撑图代理和可见关系建模；S1-42 至 S1-44 可支撑热路径解释、分支导热路径和节点-边 Pareto 搜索；"
            "S3-19 至 S3-22、S3-26、S3-40 至 S3-43 可作为多材料、层级结构和非传统瞬态热场设计的远期依据。"
            "具体结构可以从变 pitch、变半径、双股/反向双螺旋、少量支撑、局部开窗和分支热路径开始，但每一步都必须同步检查电连续性、最小间隙、"
            "自交、体积守恒、外逃可见性和制造约束。"
        ),
    },
    {
        "text": (
            "针对时域寿命层，应借 S3-01 至 S3-10、S3-14 至 S3-18 和 PX 系列，把当前“最终退化曲线/锚点代理”逐步前移到搜索中。"
            "但短期不能写成已经完成 all-at-once space-time TO；更可执行的写法是：先用稳态代理筛选，再用短时间窗、稀疏时间节点、降阶模型或代表候选退化曲线"
            "估计峰值温度、超温时间、局部蒸发速率和 20% 特征尺度退缩裕度，最后把这些风险作为 Pareto 排序或硬约束门控。"
            "这样既回应了 S3 文献中的时域难点，也不把当前 sidecar 退化结果夸大成真实全时域高保真优化。"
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
            "但每条内部都包含“结构生成 -> 快速代理筛选 -> 中保真审计 -> 锚点/高保真复核 -> 残差回写 -> 下一轮候选”的完整闭环。"
            "这样既能保留精准度，也能控制计算量。"
        ),
    },
    {
        "text": (
            "代理校准闭环路线。关键词：分层代理、RDSF/radiosity 锚点、radiosity-style audit、残差回写、不确定性量化。"
            "该方案从代理层切入，第一步整理现有 Fourier、open-cage、外螺旋和失败细颈样本，建立结构化候选库；第二步用 FirstOrder、"
            "快速温度/辐射/寿命代理和硬约束门控做初筛；第三步用 ray escape、line-network 和 radiosity-style audit 审计遮挡、外逃和热路径；"
            "第四步只对 Pareto 前沿、代理分歧大或物理风险高的候选运行 RDSF/radiosity 或 MAPDL/FirstOrder 锚点；第五步把锚点误差回写成残差校正和可信度等级。"
            "这一路线最贴近当前代码现实：承认完整 RDSF/radiosity 太贵，先把它作为少量高代价锚点，而不是强行塞进每个 RL 动作。"
            "文献对应 S1-01、S1-07、S2-02、S1-34 和 S2-01；短期产出可以是多保真代理框架、锚点误差表和消融实验。"
        ),
    },
    {
        "text": (
            "辐射边界校准路线。关键词：设计相关辐射边界、ray escape、self-shadow、net-radiation TO、RDSF 低/高分辨率锚点。"
            "该方案从辐射物理切入，先生成外螺旋、开笼、双股、局部开窗和稀疏支撑等候选；再把可见性、zero-row risk、"
            "ray blocked fraction、escape factor、self-shadow loss 和 energy balance residual 放到第一层约束；随后用 FirstOrder/line-network "
            "检查温度、电热路径和局部热点；最后对代表结构做 RDSF/radiosity 或等价热-辐射锚点，校准简化外逃因子与真实净热流之间的偏差。"
            "这一路线的价值是把“辐射收益是否真的外逃”作为主问题，避免候选靠内表面积或遮挡结构骗取代理分数。"
            "文献对应 S1-15 至 S1-24、S2-03 至 S2-06、S3-11 至 S3-13；风险是锚点少时不能把可见性指标写成真值，所以必须保留可信边界说明。"
        ),
    },
    {
        "text": (
            "RL 候选池搜索路线。关键词：PPO 候选生成、CEM/贝叶斯优化、Pareto 排序、约束 RL、异步锚点回填。"
            "该方案从搜索层切入，不把 PPO 当成唯一答案，而是让 PPO、CEM、贝叶斯优化、局部扰动和 trusted seed 共同生成候选池。"
            "每轮先用体积、外径、间隙、电连续性、温度上限和最小寿命做代理门控；再用辐射/遮挡审计和轻量寿命估计做多目标排序；"
            "然后把少量代表候选交给 FirstOrder/RDSF/MAPDL 锚点复核；最后将锚点结果作为下一轮采样权重、奖励惩罚和残差校正。"
            "这一路线既承认当前 RL 尚不完善，也保留 RL 的优势：它负责在高维参数和图语法动作中提出非直观候选，而不是独自承担真实物理裁判。"
            "文献对应 S1-01 至 S1-14、S1-38 至 S1-46；短期最适合作为比赛成果向论文实验过渡的主线。"
        ),
    },
    {
        "text": (
            "中心线图语法拓扑路线。关键词：centerline graph grammar、双股/多股螺旋、分支热路径、GNN 代理、制造约束。"
            "该方案从拓扑层切入，先把单外螺旋抽象成中心线图：节点表示电极、分叉、支撑、热岛或开窗位置，边表示导电/导热路径、半径、曲率、pitch、"
            "可见关系和最小间隙。候选可以由语法规则、局部重连、CEM 或 RL 动作生成；每个候选先通过自交、体积、最小半径、间隙和电连续性检查，"
            "再进入 FirstOrder/ray/line-network/RDSF 审计，最后用锚点校准新增结构族是否真的优于单外螺旋。"
            "这一路线能够系统回应“结构空间不足”的问题，并把你已经认可的结构判断继续向多形态拓展。"
            "文献对应 S1-09、S1-35 至 S1-37、S1-42 至 S1-44、S3-19 至 S3-22 和 S3-40 至 S3-43；风险是自由度放开后细颈、电学捷径和内遮挡假收益会重新出现，"
            "所以语法和约束检查必须一起设计。"
        ),
    },
    {
        "text": (
            "轻量时域寿命路线。关键词：固定电压退化、sidecar 锚点、space-time 热拓扑优化、TTDE、峰值温度/超温时间、蒸发退缩。"
            "该方案从寿命层切入，先承认当前最终外螺旋寿命主要是 sidecar/MAPDL-anchor 代理曲线，不把它写成完整真实退化；"
            "然后把寿命信息前移：候选初筛仍用稳态代理和辐射收益，第二层加入峰值温度、超温时间、局部蒸发速率、20% 特征尺度退缩裕度和寿命下限，"
            "第三层只对代表候选跑短时间窗、稀疏时间节点或降阶退化复核，最后对少量结构生成完整退化曲线。"
            "这一路线适合正面回答“为什么相关拓扑优化常不加时域，以及本项目如何逐步加入时域”。"
            "文献对应 S3-01 至 S3-10、S3-14 至 S3-18 和 PX-01 至 PX-10；风险是计算成本最高，所以短期应定位为轻量时域 reward 和代表候选复核。"
        ),
    },
    {
        "text": (
            "场级神经算子主动采样路线。关键词：FNO/DeepONet/XFNO、MeshGraphNets、场级代理、主动采样、多保真数据库。"
            "该方案从长期代理升级切入，先把候选几何、代理温度场、辐射审计量、line-network 指标、FirstOrder/RDSF/MAPDL 锚点和失败原因统一入库；"
            "再训练轻量残差模型或场级神经算子，输出温度场、热流场、遮挡/外逃场、蒸发风险场和不确定性；搜索时优先补充高收益高不确定、"
            "代理分歧大或频繁被策略访问的候选锚点；锚点结果继续更新模型和候选池。"
            "这一路线精度潜力最高，也最能防止 RL 钻代理漏洞，但它依赖数据治理和锚点数量，近期不宜承诺大样本高精度。"
            "文献对应 S1-05、S1-06、S1-08、S1-23、S1-34 至 S1-37、S2-01 和 S2-07 至 S2-23；适合作为后续长期研究路线或论文的展望强化。"
        ),
    },
    {
        "red": True,
        "text": (
            "综合建议是：若近期目标是稳妥产出论文，优先选“代理校准闭环路线”或“RL 候选池搜索路线”，因为它们最贴近现有代码且计算量可控；"
            "若目标是凸显物理创新，选“辐射边界校准路线”或“轻量时域寿命路线”；若目标是打开长期空间，选“中心线图语法拓扑路线”或"
            "“场级神经算子主动采样路线”。无论选哪一条，都应保留同一个底线：当前成果是工程闭环雏形和关键候选验证，"
            "RDSF/radiosity、辐射边界、RL 和退化寿命都已有入口但尚未充分自动化、充分高保真化和充分锚点化；这样写既尊重代码事实，也更符合相关文献能支撑的创新边界。"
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

    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4.2 "))
    end = next(
        i
        for i, p in enumerate(paragraphs[start + 1 :], start + 1)
        if p.text.startswith("二、调整后思路②")
    )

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
