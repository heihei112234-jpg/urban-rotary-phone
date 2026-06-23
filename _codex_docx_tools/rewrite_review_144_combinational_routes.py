from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph


DOCX_PATH = Path("综述.docx")


NEW_SECTION = [
    {
        "style": "heading",
        "text": "1.4.4 重新组合后的端到端可行方案",
    },
    {
        "red": True,
        "text": (
            "这里建议把方案改成“排列组合型闭环”，而不是把代理、RL、拓扑、时域分别写成单独模块。"
            "每个方案都应同时回答四件事：用什么代理层、用什么 RL/搜索层、用什么拓扑表达、怎样把时域寿命和高保真锚点接进去；"
            "并且每个方案内部都按短期可做、中期增强、长期升级展开。这样每条路线都可以从头执行到尾，同时又能体现不同代理、不同搜索策略和不同拓扑空间的组合差异。"
        ),
    },
    {
        "text": (
            "方案一：稳健候选池闭环。关键词：二阶多保真残差代理、PPO+CEM 候选池、外螺旋/open-cage 参数族、轻量时域寿命、MAPDL/RDSF 锚点。"
            "这条路线的代理层采用当前最现实的二阶残差代理：FirstOrder、ray escape、line-network、radiosity-style audit 和 sidecar 寿命估计负责快速给一阶特征，"
            "少量 FirstOrder/RDSF/MAPDL 锚点负责校准温度、0-3 um 辐射、寿命和辐射边界残差。搜索层不只用 PPO，而是 PPO、CEM、局部扰动、trusted seed 和 Pareto 排序共同维护候选池。"
            "拓扑层短期限定在外螺旋/open-cage、变 pitch、变半径和少量支撑这些可控参数族，避免自由拓扑重新产生细颈、自交和内遮挡假收益。"
            "时域层短期只把峰值温度、超温时间、局部蒸发速率、20% 特征尺度退缩裕度和 sidecar 退化曲线作为轻量寿命约束。"
            "中期把锚点残差回写到候选重排序和 reward；长期再把外螺旋参数族扩展到图语法。"
            "这条路线精度与效率最平衡，最适合从现有比赛成果直接过渡到论文实验。文献对应 S1-01、S1-07、S1-45、S1-46、S2-02、S1-34 和 S3-09/S3-10。"
        ),
    },
    {
        "text": (
            "方案二：辐射边界优先闭环。关键词：边界残差代理、ray escape/radiosity-style 审计、约束 RL/CEM、开笼/双股/开窗结构、RDSF 代表锚点。"
            "这条路线的代理层把辐射边界误差作为核心，而不是只预测总分：快速层使用可见性、zero-row risk、ray blocked fraction、escape factor、self-shadow loss 和 energy balance residual；"
            "二阶层专门学习“简化外逃因子/表面分片审计”和 RDSF/radiosity 锚点之间的偏差。搜索层以约束 RL、CEM 和 epsilon-constraint 排序为主，"
            "把外逃因子、遮挡损失、能量闭合、最高温和寿命下限作为硬门控或强惩罚。拓扑层不从单外螺旋出发，而从外螺旋、open-cage、双股、局部开窗、稀疏支撑和开口壳的组合出发，"
            "目标是让辐射收益真实外逃，而不是靠内表面积或遮挡结构骗取代理分数。时域层短期只对代表候选做固定电压退化复核；中期把辐射边界残差写入寿命风险；长期才做设计相关辐射边界的动态更新。"
            "这条路线物理创新最强，适合突出本项目区别于普通热沉、天线或纯几何 RL 的地方。文献对应 S1-15 至 S1-24、S2-03 至 S2-06、S3-11 至 S3-13。"
        ),
    },
    {
        "text": (
            "方案三：图语法拓扑闭环。关键词：centerline graph grammar、图残差代理/GNN、约束 PPO/局部重连、双股/多股/分支热路径、锚点校准。"
            "这条路线的代理层短期仍可用二阶残差代理，但输入不再只是半径、pitch 和面积，而是中心线图特征：节点类型、边长、曲率、半径、分叉、支撑、可见关系、热路径长度和局部遮挡。"
            "中期可把这些图特征升级为 GNN 或 MeshGraphNets；长期再发展 graph neural operator。搜索层短期用规则语法 + CEM/局部重连生成候选，中期加入约束 PPO 选择增删边、变半径、变 pitch、开窗和加支撑动作。"
            "拓扑层以双股/反向双螺旋、多股线圈、分支导电路径、局部支撑和开窗热岛为主，但每一步都同步检查电连续性、最小间隙、自交、体积守恒和外逃可见性。"
            "时域层短期用轻量寿命代理筛掉细颈和热点持续结构，中期对不同图族各补少量锚点，长期把图族差异写进残差模型。"
            "这条路线探索空间最大，适合解决“单外螺旋是否只是局部最优”的问题。文献对应 S1-09、S1-35 至 S1-37、S1-42 至 S1-44、S3-19 至 S3-22、S3-40 至 S3-43。"
        ),
    },
    {
        "text": (
            "方案四：热启动小样本高效闭环。关键词：trusted seed、小样本残差代理、贝叶斯优化/CEM、外螺旋扰动+少量图语法探索、主动采样。"
            "这条路线的代理层优先使用小样本友好的高斯过程、随机森林、梯度提升树、分位数回归或集成残差模型，不急于训练神经算子。"
            "训练集由现有最优外螺旋、失败 Fourier 细颈、若干人工规则结构和少量锚点组成。搜索层以贝叶斯优化、CEM 和候选池重采样为主，PPO 只在可信区域附近精修，"
            "避免从空白空间盲搜。拓扑层短期围绕外螺旋做局部扰动，中期强制保留一部分预算给双股、开窗、支撑和分支图语法候选。"
            "时域层用低成本寿命风险项做第一轮筛选，只对高收益高不确定、代理分歧大或形态新颖的候选补 RDSF/MAPDL/退化锚点。"
            "这条路线效率最高，适合锚点很少、算力有限但需要尽快形成可复现实验的阶段；风险是容易依赖现有最优附近，所以必须保留探索预算。"
            "文献对应 S1-16、S1-17、S1-23、S1-38 至 S1-40、S1-41、S1-45、S2-02 和 S1-34。"
        ),
    },
    {
        "text": (
            "方案五：寿命驱动拓扑闭环。关键词：寿命残差代理、constrained RL/Pareto、拓扑搜索+轻量时域、固定电压退化、space-time TO 远期对标。"
            "这条路线把拓扑优化和时域复合目标从一开始绑在一起。代理层不只校准瞬时温度和辐射，而专门预测寿命风险残差：峰值温度、热点持续时间、局部蒸发速率、退缩裕度、sidecar 与锚点退化曲线偏差。"
            "搜索层采用 constrained RL、Pareto 排序或 epsilon-constraint，把寿命下限、最高温、超温时间和几何退缩作为硬约束或强惩罚。"
            "拓扑层可以从外螺旋参数族开始，也可以加入少量图语法候选，但所有候选都必须经过轻量时域筛选后才能进入高保真锚点。"
            "短期是“拓扑候选 + 轻量时域寿命约束 + 代表锚点退化复核”；中期把时域指标前移到 reward 和残差代理；长期再对标严格 space-time topology optimization。"
            "这条路线最能回应“拓扑优化和时域复合本质上是一体的”这一主线。文献对应 S3-01 至 S3-10、S3-14 至 S3-18、PX-01 至 PX-10，并与 S1-46 的约束策略结合。"
        ),
    },
    {
        "text": (
            "方案六：场级代理长期闭环。关键词：多保真训练集、FNO/DeepONet/XFNO、MeshGraphNets、主动采样、代理-RL 环境。"
            "这条路线不是近期第一承诺，而是数据积累后的长期方案。代理层从结构化训练集开始，收集候选几何、一阶代理场、辐射审计量、line-network 指标、RDSF/MAPDL 锚点、退化曲线和失败原因；"
            "短期先训练轻量残差模型，中期再训练 FNO/DeepONet/XFNO 或 MeshGraphNets 输出温度场、热流场、遮挡/外逃场、蒸发风险场和不确定性。"
            "搜索层可以是 PPO、CEM 或主动学习策略，核心不是让 RL 直接相信神经算子，而是让 RL 优先访问高收益高不确定、代理分歧大或形态新颖的候选，并触发补锚点。"
            "拓扑层既可以支持规则体素/SDF，也可以支持中心线图；若以 open-cage 和分支网络为主，GNN/graph operator 比普通 FNO 更合适。"
            "时域层短期只学习寿命风险残差，长期再发展时域场级代理。"
            "这条路线泛化潜力最高，但依赖锚点数量和数据治理，适合写为长期升级和展望，而不是当前比赛成果已经完成的内容。文献对应 S1-05、S1-06、S1-08、S1-34 至 S1-37、S2-01、S2-07 至 S2-23。"
        ),
    },
    {
        "red": True,
        "text": (
            "综合建议是：近期主线优先选方案一“稳健候选池闭环”，因为它把二阶残差代理、候选池搜索、外螺旋/open-cage 拓扑和轻量时域寿命放在同一条可执行链路里；"
            "若论文想突出物理差异，可把方案二作为主线或关键消融；若想突破结构空间，可把方案三作为第二阶段；若锚点和算力很少，方案四最高效；"
            "若要强化“拓扑优化与时域复合本质一体”，方案五最适合；方案六则作为长期场级代理升级。"
            "这些方案不是 A 到 E 的逐步叠加，而是代理、RL/搜索、拓扑表达和时域复核的不同排列组合；每条都能从短期简化版执行到中长期增强版。"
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

    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4.4 "))
    end = next(i for i, p in enumerate(paragraphs[start + 1 :], start + 1) if p.text.startswith("二、调整后思路②"))

    old_block = paragraphs[start:end]
    anchor = paragraphs[end]
    heading_style_name = paragraphs[start].style.name
    body_style_name = paragraphs[start + 1].style.name if start + 1 < len(paragraphs) else None

    for item in NEW_SECTION:
        style_name = heading_style_name if item.get("style") == "heading" else body_style_name
        insert_before(anchor, item["text"], style_name=style_name, red=item.get("red", False))

    for paragraph in old_block:
        paragraph._element.getparent().remove(paragraph._element)

    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
