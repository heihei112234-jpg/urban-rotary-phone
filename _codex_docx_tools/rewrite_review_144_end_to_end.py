from docx import Document
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph
from docx.oxml import OxmlElement


DOCX_PATH = "综述.docx"


NEW_SECTION = [
    {
        "style": "heading",
        "text": "1.4.4 重新组合后的端到端可行方案",
    },
    {
        "red": True,
        "text": (
            "下面的方案不再按编号顺序逐步叠加，而是改成多条可以独立从头执行到尾的研究路线。"
            "每条路线内部都按“结构生成/候选池 -> 快速代理筛选 -> 中保真辐射与热路径审计 -> "
            "高保真或锚点复核 -> 残差回写/下一轮搜索 -> 论文产出”的闭环展开；差别只在于"
            "起点、候选生成方式、代理重点和时域寿命处理方式不同。这样既能保持精度和效率并重，"
            "也能避免把所有内容写成同一条由浅入深的单一路线。"
        ),
    },
    {
        "text": (
            "多保真候选池路线。关键词：多保真拓扑优化、候选池搜索/"
            "CEM、PPO/约束 RL、Pareto 排序、MAPDL 锚点回写。该方案从已有 Fourier、open-cage "
            "和外螺旋候选族出发，不把 RL 当作唯一搜索器，而是让 PPO、交叉熵方法 CEM、局部扰动"
            "和候选池重排序共同提出结构。第一层用 FirstOrder、体积/外径/间隙/电连续性约束和"
            "0-3 um 辐射代理快速筛选；第二层用 RDSF/radiosity、ray escape 和 line-network "
            "审计遮挡、逃逸、热点和热路径；第三层只对 Pareto 前沿、高潜力但高风险、以及代理分歧"
            "大的候选做 MAPDL-anchor 或等价高保真复核；最后把高保真误差回写成残差校正或候选惩罚。"
            "文献上主要对应 S1-01 至 S1-14 的代理+RL拓扑/形状优化闭环，S1-45/S1-46 的"
            "多目标与约束策略，以及 S1-07、S2-02 的多保真思想。优点是最贴近现有代码和比赛成果，"
            "短期就能形成可复现实验；风险是结构空间仍偏受控，所以必须在 Pareto 集里保留形态多样性，"
            "不能只让最高分外螺旋一家独大。"
        ),
    },
    {
        "text": (
            "辐射边界与遮挡逃逸路线。关键词：设计相关辐射边界、radiosity/net-radiation "
            "TO、ray escape、self-shadow、外逃因子审计。该方案从“辐射收益是否真实外逃”出发，"
            "先生成外螺旋、开笼、双股、局部开窗和稀疏支撑等候选，再把可见性、视因子零行风险、"
            "self-shadow loss、ray blocked fraction、escape factor 和 energy balance residual "
            "作为第一等约束，而不是后处理展示项。通过快速射线/表面分片 radiosity 筛掉靠内表面、"
            "遮挡或局部封闭骗取面积收益的结构；再用 FirstOrder/line-network 检查温度与电热路径；"
            "最后用少量高保真热-辐射锚点校准边界条件。文献上主要对应 S1-15 至 S1-24 的辐射/"
            "发射器代理和 RL 局部组合，S2-03 至 S2-06 的导热-辐射耦合与辐射边界代理，以及 "
            "S3-11 至 S3-13 的瞬态辐射边界和设计相关辐射拓扑。优点是最能凸显本项目区别于普通"
            "热沉、天线或纯几何 RL 的物理特色；风险是中保真遮挡指标与高保真辐射边界的一致性要"
            "通过锚点校准，否则容易把“可见性指标”写成未经验证的经验分数。"
        ),
    },
    {
        "text": (
            "轻量时域寿命路线。关键词：space-time 热拓扑优化、TTDE、峰值温度"
            "约束、超温时间、蒸发退缩寿命。该方案从寿命目标出发，不再只把 ConstantVoltage/"
            "MAPDL-anchor 放在最终展示，而是把全寿命 0-3 um 外逃能量、峰值温度、超温时间、"
            "局部蒸发速率、20% 特征尺度退缩裕度和寿命下限前移到候选排序。具体做法是：先用快速"
            "稳态代理筛出几何合理且辐射收益高的候选；再对代表候选做短时间窗、降阶或稀疏时间节点"
            "退化评估；随后用时域风险修正 reward，把“瞬时高辐射但很快烧蚀/失效”的结构从 Pareto "
            "前沿中剔除；最后对少量结构做完整退化曲线复核。文献上主要对应 S3-01 至 S3-10 的 "
            "space-time、瞬态热 TO、TTDE、峰值温度和温度约束，S3-14 至 S3-18 的蒸发、非线性"
            "热传导和器件响应，以及 PX-01/PX 系列的物理残差与边界约束。优点是能正面回答“为什么"
            "相近拓扑优化常常不加时域，以及本项目如何逐步加入时域”；风险是计算成本最高，因此短期"
            "应定位为轻量时域 reward 和代表候选复核，而不是夸称已完成严格 all-at-once space-time TO。"
        ),
    },
    {
        "text": (
            "场级神经算子与主动采样路线。关键词：场级代理、FNO/DeepONet/XFNO、GNN/"
            "MeshGraphNets、不确定性量化、主动采样。该方案从“把分散代理统一成可校准场级代理”"
            "出发，先把已有候选池、FirstOrder 输出、ray/RDSF/line-network 审计量和 MAPDL 锚点"
            "整理成结构化数据；然后训练轻量残差模型、FNO/DeepONet/XFNO 或中心线 GNN，使模型"
            "输出温度场、热流场、辐射风险场、逃逸/遮挡场、蒸发风险和不确定性；搜索阶段不只看"
            "预测收益，还看置信度，对高收益高不确定、代理之间分歧大、或策略反复访问的结构优先补"
            "高保真锚点；锚点结果再回写更新代理。文献上主要对应 S1-05/S1-06/S1-08 的场预测"
            "代理+RL，S1-23/S1-34 的小样本与 UQ，S1-35 至 S1-37 的图代理，以及 S2-01、"
            "S2-07 至 S2-23 的神经算子、端到端热拓扑预测和工程代理。优点是长期精度和泛化能力"
            "最好，也最能防止 RL 钻代理漏洞；风险是数据治理和锚点数量要求较高，近期应先做残差"
            "校正和不确定性排序，不宜承诺大样本高精度场预测。"
        ),
    },
    {
        "text": (
            "中心线图语法路线。关键词：centerline graph grammar、图代理、"
            "分支热路径、双螺旋/多股结构、制造约束。该方案从结构空间不足出发，把单外螺旋扩展为"
            "中心线图：节点表示电极、分叉、支撑、局部开窗或热岛，边表示导电/导热路径、曲率、半径、"
            "pitch、可见关系和最小间隙。候选生成可以由语法规则、CEM/进化搜索、RL 动作或局部重连"
            "共同完成；每个候选先过电连续性、自交、最小半径、体积和制造规则，再过 FirstOrder、"
            "ray escape、RDSF/radiosity 与寿命代理；高保真锚点则用于校准新增结构族是否真的优于"
            "单外螺旋。文献上主要对应 S1-09 的 GNN+PPO+遮挡控制，S1-35 至 S1-37 的图神经代理，"
            "S1-42 至 S1-44 的热路径解释和节点-边晶格/Pareto 搜索，以及 S3-19 至 S3-22、"
            "S3-26、S3-40 至 S3-43 的多材料、层级结构和非传统瞬态热场设计。优点是能突破当前"
            "单一形态瓶颈；风险是结构自由度一旦放开，细颈、电学捷径、内遮挡假收益和不可制造自交会"
            "重新出现，所以语法必须和约束检查同步设计。"
        ),
    },
    {
        "text": (
            "混合热启动与小样本高效搜索路线。关键词：深度学习热启动、候选池重采样、"
            "贝叶斯优化/CEM、少样本辐射数据增强、可信种子。该方案从效率出发，先用现有最优外螺旋、"
            "失败 Fourier 细颈案例和若干人工规则结构构造 trusted seed；再借深度学习或简单代理"
            "学习“好结构附近的扰动方向”，由 CEM、贝叶斯优化或进化重采样快速扩展候选池；RL 只在"
            "可信区域附近精修，不从空白空间盲搜。每轮搜索都用硬约束门控、快速代理、辐射/遮挡审计、"
            "轻量寿命估计和少量高保真锚点组成闭环，锚点结果反过来更新 seed 权重和采样分布。文献上"
            "主要对应 S1-16/S1-17/S1-38 至 S1-40 的热启动、半监督/物理信息 RL 和制造约束，"
            "S1-23 的小样本辐射数据增强，S1-41/S1-45 的多目标排序，以及 S2/PX 的物理校准思路。"
            "优点是搜索效率最高，适合比赛成果向论文实验过渡；风险是可能过度依赖现有最优附近，"
            "因此需要强制保留一部分探索预算给图语法新结构和辐射边界差异大的候选。"
        ),
    },
    {
        "red": True,
        "text": (
            "综合建议不是按编号逐项叠加，而是按论文目标选择一条主路线，同时把其它路线"
            "作为可替换模块或消融对照：若目标是最快形成稳健论文，选多保真候选池路线或混合热启动路线；"
            "若目标是突出物理创新，选辐射边界与遮挡逃逸路线或轻量时域寿命路线；若目标是后续长期研究，"
            "选场级神经算子路线或中心线图语法路线。无论选择哪一条，都必须保留同一个底线："
            "承认 S1 文献已证明代理+RL+拓扑/形状优化并非空白；用 S1/S2/S3/PX 中的辐射边界、"
            "遮挡逃逸、时域寿命、多保真代理和结构语法来定义本项目的真实缺口；当前比赛成果只表述为"
            "工程闭环雏形和关键候选验证，不能夸大为已经完成成熟的 space-time 多保真代理-RL "
            "拓扑优化系统。"
        ),
    },
]


def insert_before(anchor, text, style=None, red=False):
    new_p = OxmlElement("w:p")
    anchor._p.addprevious(new_p)
    paragraph = Paragraph(new_p, anchor._parent)
    if style is not None:
        paragraph.style = style
    run = paragraph.add_run(text)
    if red:
        run.font.color.rgb = RGBColor(255, 0, 0)
    return paragraph


def main():
    doc = Document(DOCX_PATH)
    paragraphs = doc.paragraphs

    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4.4 "))
    end = next(
        i
        for i, p in enumerate(paragraphs[start + 1 :], start + 1)
        if p.text.startswith("二、调整后思路②")
    )

    old_block = paragraphs[start:end]
    anchor = paragraphs[end]
    heading_style = paragraphs[start].style

    for item in NEW_SECTION:
        style = heading_style if item.get("style") == "heading" else None
        insert_before(anchor, item["text"], style=style, red=item.get("red", False))

    for paragraph in old_block:
        paragraph._element.getparent().remove(paragraph._element)

    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
