from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph


DOCX_PATH = Path("综述.docx")


SECTION_141 = [
    {
        "style": "heading",
        "text": "1.4.1 为什么完整闭环少：难点与时域缺口",
    },
    {
        "text": (
            "先要修正口径：代理模型 + RL + 拓扑/形状优化并不是没人做。S1-01 至 S1-14 已经形成第一梯度证据，包括 SADRL 天线拓扑、"
            "CNN/MLP/DNN 代理环境、U-net 热场代理、3D U-Net 瞬态热预测、多保真 RL、换热器 DRL、离散单元拓扑和声学拓扑动作策略。"
            "因此真正少见的不是“代理 + RL + 拓扑优化”本身，而是把这套框架同时放进高温钨发射结构、0-3 um 外逃辐射、自遮挡/逃逸、"
            "蒸发寿命、复合时间和 MAPDL/高保真锚点回写的完整闭环。"
        ),
    },
    {
        "text": (
            "结合当前代码现实，难点应收束为五个核心问题，而不是泛泛列“七个问题”。第一是设计相关辐射边界难以闭环："
            "open-cage、外螺旋、支撑和分支结构会不断改变视因子、自遮挡、escape factor、内部辐射交换和开放边界。S2-03、S2-04、S3-11 至 S3-13 "
            "说明这种边界不能当作固定换热系数处理；而当前完整 RDSF/radiosity 计算代价高，更多只能作为代表锚点或简化审计的校准对象。"
        ),
    },
    {
        "text": (
            "第二是自遮挡与外逃因子容易让代理误判。S1-15 至 S1-24 说明辐射、吸收、发射率和热发射器方向已有代理或 ML/RL 局部组合，"
            "但它们多是多层膜、超材料、近场传热或谱形逆设计，动作空间主要是层厚、材料和单元参数。当前三维 open-cage 候选真正关心的是"
            "0-3 um 短波辐射是否能外逃，而不是内表面积或遮挡结构在代理上虚高。因此，外逃因子、self-shadow、zero-row risk 和能量闭合残差必须进入可信度判断。"
        ),
    },
    {
        "text": (
            "第三是时域退化不能端到端放进每轮搜索。S3-01 至 S3-10 说明 space-time FEM、瞬态 TO、TTDE、峰值温度和温度约束已有基础，"
            "但这些工作多数还没有同时叠加 RL、设计相关辐射边界、外逃遮挡和钨蒸发寿命。当前更现实的做法是用峰值温度、超温时间、局部蒸发速率、"
            "退缩裕度和少量代表候选退化曲线压缩时域，而不是每个候选都跑完整固定电压退化。退缩裕度的价值在于把“几何移动边界”转成可检查的静态安全余量，"
            "等效时间压缩则可把高温段损伤折算进寿命风险。"
        ),
    },
    {
        "text": (
            "第四是多保真代理误差会被 RL/搜索放大。S1-07 的多保真 RL、S2-02 的多保真生成式拓扑设计、S1-34 的 DeepONet-UQ、"
            "S1-23 的小样本辐射增强和 S2-15 至 S2-23 的神经算子文献都指向同一件事：代理不能只输出预测值，还要输出可信度或残差边界。"
            "当前 FirstOrder、ray、line-network、radiosity-style audit 和 sidecar 各自有适用边界，RL 又容易钻代理漏洞，因此必须有二阶残差校准、"
            "主动采样、锚点回写和一致性抽查。"
        ),
    },
    {
        "text": (
            "第五是拓扑自由度与工程约束冲突。自由体素拓扑看起来自由，但在导电发热体中可能产生电学捷径、微米级细颈、不可制造自交和无效内表面；"
            "过强参数化又容易把搜索限制在单一外螺旋附近。S1-35 至 S1-37 的图代理，S1-42 至 S1-44 的热路径解释、分支热路径和节点-边 Pareto 搜索，"
            "以及 S3-19 至 S3-22 的多材料/层级瞬态热结构，都说明后续更适合走 centerline graph grammar，并把电连续性、最小间隙、体积、外逃可见性和制造约束作为硬门控。"
        ),
    },
    {
        "text": (
            "另外还有两个更适合放进论文实验设计的难点：一是缺少公开 baseline，需要自建初始圆柱、手工外螺旋、稳态优化、不带遮挡修正、不带退化约束、"
            "不带残差校准等对照；二是多层代理误差验证成本高，需要用少量 RDSF/MAPDL/退化锚点做随机抽查、残差回写和 ablation。"
            "这两个问题不一定作为物理主难点展开，但能直接支撑后续 Results 和 Ablation study。"
        ),
    },
]


REPLACEMENTS = {
    "本节把相关文献库中的 142 个条目按证据强度重新归纳：S1-01 至 S1-14 证明代理 + RL + 拓扑/形状优化框架已经存在；S1-15 至 S1-24 说明辐射、发射率、吸收器和热发射器方向已经做到局部组合；S1-25 至 S1-46、S2-01 至 S2-23、S3-01 至 S3-63 和 PX-01 至 PX-10 则分别支撑复合时间目标、场级代理、多保真可信度、辐射边界、结构语法、约束多目标 reward 和 PINN/GNN 等补强路线。下面四个小节对应四个问题：难点在哪里、比赛成果解决了什么、文献能借什么、最后可组合成哪些方案。":
    "本节把相关文献库中的 142 个条目按证据强度重新归纳：S1-01 至 S1-14 证明代理 + RL + 拓扑/形状优化框架已经存在；S1-15 至 S1-24 说明辐射、发射率、吸收器和热发射器方向已经做到局部组合；S1-25 至 S1-46、S2-01 至 S2-23、S3-01 至 S3-63 和 PX-01 至 PX-10 则分别支撑复合时间目标、场级代理、多保真可信度、辐射边界、结构语法、约束多目标 reward 和 PINN/GNN 等补强路线。本文的课题本质可概括为：在高温真空钨发射体中，寻找一种拓扑/形状，使其在固定电压、短波外逃辐射、自遮挡和蒸发退缩共同作用下获得更高的全寿命有效辐射收益。下面四个小节对应四个问题：难点在哪里、比赛成果解决了什么、文献能借什么、最后可组合成哪些方案。",
    "针对时域寿命层，应借 S3-01 至 S3-10、S3-14 至 S3-18 和 PX 系列，把当前“最终退化曲线/锚点代理”逐步前移到搜索中。但短期不能写成已经完成 all-at-once space-time TO；更可执行的写法是：先用稳态代理筛选，再用短时间窗、稀疏时间节点、降阶模型或代表候选退化曲线估计峰值温度、超温时间、局部蒸发速率和 20% 特征尺度退缩裕度，最后把这些风险作为 Pareto 排序或硬约束门控。这些时域指标也可以进入二阶残差代理，作为寿命风险修正项，而不是一开始就训练完整时域神经算子。":
    "针对时域寿命层，应借 S3-01 至 S3-10、S3-14 至 S3-18 和 PX 系列，把当前“最终退化曲线/锚点代理”逐步前移到搜索中。但短期不能写成已经完成 all-at-once space-time TO；更可执行的写法是：先用稳态代理筛选，再用短时间窗、稀疏时间节点、降阶模型或代表候选退化曲线估计峰值温度、超温时间、局部蒸发速率和 20% 特征尺度退缩裕度，必要时用等效时间压缩把高温段损伤折算到寿命风险中，最后把这些风险作为 Pareto 排序或硬约束门控。这些时域指标也可以进入二阶残差代理，作为寿命风险修正项，而不是一开始就训练完整时域神经算子。",
    "方案一：稳健候选池闭环。关键词：二阶多保真残差代理、PPO+CEM 候选池、外螺旋/open-cage 参数族、轻量时域寿命、MAPDL/RDSF 锚点。这条路线的代理层采用当前最现实的二阶残差代理：FirstOrder、ray escape、line-network、radiosity-style audit 和 sidecar 寿命估计负责快速给一阶特征，少量 FirstOrder/RDSF/MAPDL 锚点负责校准温度、0-3 um 辐射、寿命和辐射边界残差。搜索层不只用 PPO，而是 PPO、CEM、局部扰动、trusted seed 和 Pareto 排序共同维护候选池。拓扑层短期限定在外螺旋/open-cage、变 pitch、变半径和少量支撑这些可控参数族，避免自由拓扑重新产生细颈、自交和内遮挡假收益。时域层短期只把峰值温度、超温时间、局部蒸发速率、20% 特征尺度退缩裕度和 sidecar 退化曲线作为轻量寿命约束。中期把锚点残差回写到候选重排序和 reward；长期再把外螺旋参数族扩展到图语法。这条路线精度与效率最平衡，最适合从现有比赛成果直接过渡到论文实验。文献对应 S1-01、S1-07、S1-45、S1-46、S2-02、S1-34 和 S3-09/S3-10。":
    "方案一：稳健候选池闭环。关键词：二阶多保真残差代理、PPO+CEM 候选池、外螺旋/open-cage 参数族、分层 reward、轻量时域寿命、MAPDL/RDSF 锚点。这条路线的代理层采用当前最现实的二阶残差代理：FirstOrder、ray escape、line-network、radiosity-style audit 和 sidecar 寿命估计负责快速给一阶特征，少量 FirstOrder/RDSF/MAPDL 锚点负责校准温度、0-3 um 辐射、寿命和辐射边界残差。搜索层不只用 PPO，而是 PPO、CEM、局部扰动、trusted seed 和 Pareto 排序共同维护候选池；reward 建议分层处理：温度、体积、间隙和电连续性先做硬约束门控，超温时间、蒸发速率和退缩裕度作为寿命软惩罚，0-3 um 外逃辐射作为主目标，多样性项用于防止候选池早熟。拓扑层短期限定在外螺旋/open-cage、变 pitch、变半径和少量支撑这些可控参数族，避免自由拓扑重新产生细颈、自交和内遮挡假收益。时域层短期只把峰值温度、超温时间、局部蒸发速率、20% 特征尺度退缩裕度和 sidecar 退化曲线作为轻量寿命约束。中期把锚点残差回写到候选重排序和 reward；长期再把外螺旋参数族扩展到图语法。这条路线精度与效率最平衡，最适合从现有比赛成果直接过渡到论文实验。文献对应 S1-01、S1-07、S1-45、S1-46、S2-02、S1-34 和 S3-09/S3-10。",
    "综合建议是：近期主线优先选方案一“稳健候选池闭环”，因为它把二阶残差代理、候选池搜索、外螺旋/open-cage 拓扑和轻量时域寿命放在同一条可执行链路里；若论文想突出物理差异，可把方案二作为主线或关键消融；若想突破结构空间，可把方案三作为第二阶段；若锚点和算力很少，方案四最高效；若要强化“拓扑优化与时域复合本质一体”，方案五最适合；方案六则作为长期场级代理升级。这些方案不是逐步叠加，而是代理、RL/搜索、拓扑表达和时域复核的不同排列组合；每条都能从短期简化版执行到中长期增强版。":
    "综合建议是：近期主线优先选方案一“稳健候选池闭环”，因为它把二阶残差代理、候选池搜索、外螺旋/open-cage 拓扑和轻量时域寿命放在同一条可执行链路里；若论文想突出物理差异，可把方案二作为主线或关键消融；若想突破结构空间，可把方案三作为第二阶段；若锚点和算力很少，方案四最高效；若要强化“拓扑优化与时域复合本质一体”，方案五最适合；方案六则作为长期场级代理升级。这些方案不是逐步叠加，而是代理、RL/搜索、拓扑表达和时域复核的不同排列组合；每条都能从短期简化版执行到中长期增强版。后续实验设计可围绕 baseline 和 ablation 展开：初始圆柱、手工外螺旋、稳态优化、不带遮挡修正、不带退化约束、不带二阶残差校准等都可以作为对照，以证明每个模块确实贡献了有效外逃辐射、寿命和可信度提升。",
}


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


def replace_exact_paragraphs(doc: Document) -> None:
    replaced = 0
    for paragraph in doc.paragraphs:
        old_text = paragraph.text
        if old_text in REPLACEMENTS:
            first_run = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
            for run in paragraph.runs:
                run.text = ""
            first_run.text = REPLACEMENTS[old_text]
            replaced += 1
    if replaced != len(REPLACEMENTS):
        raise RuntimeError(f"Expected {len(REPLACEMENTS)} paragraph replacements, made {replaced}")


def replace_section_141(doc: Document) -> None:
    paragraphs = doc.paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4.1 "))
    end = next(i for i, p in enumerate(paragraphs[start + 1 :], start + 1) if p.text.startswith("1.4.2 "))
    old_block = paragraphs[start:end]
    anchor = paragraphs[end]
    heading_style_name = paragraphs[start].style.name
    body_style_name = paragraphs[start + 1].style.name if start + 1 < len(paragraphs) else None
    for item in SECTION_141:
        style_name = heading_style_name if item.get("style") == "heading" else body_style_name
        insert_before(anchor, item["text"], style_name=style_name, red=item.get("red", False))
    for paragraph in old_block:
        paragraph._element.getparent().remove(paragraph._element)


def main() -> None:
    doc = Document(DOCX_PATH)
    replace_exact_paragraphs(doc)
    replace_section_141(doc)
    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
