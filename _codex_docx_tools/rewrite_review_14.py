from docx import Document
from docx.shared import RGBColor
from docx.text.paragraph import Paragraph
from docx.oxml import OxmlElement


DOCX_PATH = "综述.docx"


NEW_SECTION = [
    {
        "style": "heading",
        "text": "1.4 后续推荐方案：按四个问题重做研究路线",
    },
    {
        "red": True,
        "text": (
            "本节不再直接罗列短期、中期、长期方案，而是先回答四个问题：为什么公开文献中很少出现“代理模型 + RL + 拓扑优化 + 高温热辐射寿命 + 复合时间”的完整闭环；这些难点中，当前比赛工作已经覆盖了哪些、哪里仍不足；针对不足可以从 S1、S2、S3 和 PX 文献中借哪些方法；最后再把这些方法重新组合成几条可执行方案。这样的写法可以避免把“已有代理 + RL + 拓扑优化”误写成空白，同时把真正缺口收束到高温辐射、自遮挡、蒸发寿命、复合时间和高保真回写。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.1 为什么完整闭环少：难点与时域缺口",
    },
    {
        "text": (
            "首先要修正问题口径：代理模型 + RL + 拓扑/形状优化并不是没人做。S1-01 到 S1-09 已经给出很强的方法近邻，包括 SADRL 天线拓扑、CNN/MLP/DNN 代理环境、U-net 热场代理、3D U-Net 瞬态热预测、多保真 RL 和 GNN + PPO 的遮挡控制。因此真正少见的不是“代理 + RL + 拓扑优化”本身，而是把这套框架同时放进高温钨发射结构、0-3 um 外逃辐射、自遮挡/逃逸、蒸发寿命、复合时间和 MAPDL/高保真锚点回写的完整闭环。"
        ),
    },
    {
        "text": (
            "难点一是几何拓扑变化会直接改变辐射边界。S1-15、S1-18、S1-19 说明红外薄膜、发射率工程和辐射传热可以用 RL 或代理来优化，但这些对象多是多层膜、超材料或近场参数，动作空间主要是材料、层厚和单元参数。open-cage、外螺旋、支撑、分支结构则会不断改变视因子、自遮挡、escape factor 和开放边界，S3-12、S3-13 也说明设计相关辐射边界本身就是拓扑优化难题。换言之，辐射 reward 不是固定函数，而会随几何关系突变。"
        ),
    },
    {
        "text": (
            "难点二是高温电热-辐射-蒸发强耦合会放大代理误差。高温发射体不是单纯的导热或稳态光谱问题；焦耳热、电阻、温度相关热物性、T^4 辐射、0-3 um 谱段收益和蒸发退缩会互相影响。S3-14 把蒸发纳入 PINN/拓扑优化，S3-15、S3-16 处理瞬态非线性导热和大温差热物性，都说明这类问题不能只靠低保真稳态评分。RL 如果长期在一个有偏代理上探索，会主动钻代理漏洞，得到“代理上很好、真实中不稳”的假最优。"
        ),
    },
    {
        "text": (
            "难点三是样本和保真度链条很重。S1-07 的多保真 RL、S2-02 的多保真生成式拓扑设计、S1-34 的 DeepONet-UQ 和 S1-23 的小样本辐射数据增强都指向同一个事实：代理不能只给一个预测值，还要知道自己什么时候不可靠。可是高温热-辐射-退化样本昂贵，完整 MAPDL/辐射/退化复核不可能放进每一个 RL 动作，因此需要低保真筛选、中保真审计、高保真锚点和残差回写的分层机制。"
        ),
    },
    {
        "text": (
            "难点四是拓扑表达和工程约束很容易互相冲突。自由体素拓扑看起来自由，但在导电发热体中可能产生电学捷径、微米级细颈、不可制造自交和无效内表面；过强参数化又容易把搜索限制在单一外螺旋附近。S1-35、S1-36、S1-37 的图代理，S1-42、S1-43 的热路径解释，以及 S1-44 的节点-边晶格/Pareto 思路，说明后续更适合把结构写成 centerline graph grammar，而不是一开始就做无约束自由体素 RL。"
        ),
    },
    {
        "text": (
            "还要特别把“为什么相近的拓扑优化常常不加时域”说清楚。时域拓扑优化不是没有，S3-01 到 S3-10 已经覆盖 space-time FEM、瞬态 TO 时间/内存压缩、Lyapunov/POD 降阶、TTDE、峰值温度和温度约束；问题在于这些工作多数仍是导热或热结构目标，尚未同时叠加 RL、辐射外逃、设计相关视因子和蒸发寿命。很多辐射/热发射器优化只看稳态谱或单点效率，是因为加入时域后要保存温度历史、几何退缩历史和伴随/残差历史，计算成本和误差传播都会急剧上升。对本项目而言，不能忽略时域，但也不宜一上来声称已完成严格 space-time TO。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.2 当前比赛成果已覆盖什么，哪里不足",
    },
    {
        "text": (
            "当前比赛工作已经覆盖了完整闭环的雏形。结构生成层有 Fourier 半径前沿、open-cage/外螺旋参数族、PPO/RL 候选池和重排序；快速评价层有 FirstOrder、RDSF/radiosity、ray escape、line-network 等代理或诊断；复核层有 ConstantVoltage/MAPDL-anchor 退化曲线。这一点与 S1-01 的“粗筛 -> 代理环境 -> RL 精修 -> 高保真复核”和 S1-07 的多保真思路是同构的，但目前还不能说已经形成成熟的可训练多保真代理-RL系统。"
        ),
    },
    {
        "text": (
            "在辐射和遮挡方面，当前工作不是完全没有物理量。最终构型指标中已经有 average visibility、self-shadow loss、radiosity escape factor、ray blocked fraction、zero-row risk、energy balance residual 等诊断；最终外螺旋也给出了约 5.19 倍 0-3 um 辐射代理提升、自遮挡损失约 7.67%、最高温低于 3000 C 等结果。这些内容对应 S3-12、S3-13 所强调的设计相关辐射边界问题的工程雏形，但它们仍主要是代理量、审计量或锚点量，还没有统一成随结构变化稳定更新的高保真辐射边界模型。"
        ),
    },
    {
        "text": (
            "在寿命和时域方面，当前工作已经把蒸发退缩和固定电压退化纳入最终验证。`outer_helix_final_23_margin` 的 ConstantVoltage/MAPDL-anchor 曲线给出约 65.13 h 寿命，相对圆柱一阶基准约 132.5%；FirstOrder/RDSF 也能输出热点位置、侧壁温度、能量闭合和寿命诊断。但这仍更接近“最终候选的退化复核”而不是 S3-01 式 all-at-once space-time 优化，也不是每个 RL 动作都携带完整温度历史、超温时间和几何退缩重评价。"
        ),
    },
    {
        "text": (
            "在结构搜索方面，当前工作已经证明了 Fourier 细颈路线的失效，并把结构从局部缩颈升阻转向长导电路径外螺旋，这是很有价值的工程论证。它覆盖了“为什么不能只靠轴对称半径函数”的问题，也把单层外螺旋作为可解释候选锁定下来。不足在于结构空间仍偏受控：最终形态主要集中在单层外螺旋/open-cage 附近，双股、多分支、支撑-辐射混合、局部开窗、多材料或层级结构还没有系统进入候选池。"
        ),
    },
    {
        "text": (
            "因此，当前成果可客观表述为：已经有代理环境、辐射/遮挡审计、候选池重排和 MAPDL-anchor 复核的工程闭环；已经初步覆盖温度、0-3 um 辐射、寿命、遮挡、间隙、体积和外径约束；但不足是代理分散、误差边界不够统计化，reward 仍偏手工加权，时域目标主要后处理化，结构语法仍不够丰富，且高保真锚点数量不足以训练稳定残差模型。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.3 针对不足可借鉴的文献思路",
    },
    {
        "text": (
            "针对代理分散和可信度不足，可以走三条路线。第一条是保留现有 FirstOrder/RDSF/ray/line-network，把它们整理成 policy metrics、proxy metrics、screen metrics 和 anchor metrics，再借 S1-07、S2-02 做多保真残差回写；第二条是借 S1-05、S1-06、S2-01、S2-15/S2-16 做场级代理，让模型输出温度场、辐射风险场、逃逸场和蒸发风险，而不是只输出 life score；第三条是借 S1-34 和 S1-23 给代理加不确定性和主动采样，对高收益、高不确定或策略反复访问的候选优先做高保真锚点。"
        ),
    },
    {
        "text": (
            "针对遮挡、视因子和外逃边界，可以把现有 self-shadow、escape factor、RDSF/radiosity 从“后处理审计”提升为“训练内评价层”。方案一是借 S3-13 的 radiosity/net-radiation TO，把表面间辐射交换和外逃因子作为候选排序指标；方案二是借 S3-12/S2-04 的设计相关辐射边界，明确每次几何变化都要更新辐射边界；方案三是保留快速 ray escape 作为中保真筛选器，先保证结构不会靠大量内表面或复杂遮挡骗取 0-3 um 面积收益。"
        ),
    },
    {
        "text": (
            "针对时域不足，可以先做轻量时域 reward，而不是一步到位做完整 space-time TO。第一种是借 S3-07 的 TTDE 思路，把全寿命短波外逃能量、升温过程和热耗散效率写入目标；第二种是借 S3-09、S3-10，把峰值温度、超温时间和局部蒸发控制层作为硬约束或强惩罚；第三种是借 S3-05 的 Lyapunov/POD 或 S3-02 的时间/内存压缩思想，在少数代表结构上做降阶时域复核；第四种是借 S3-14/PX-01，把蒸发退缩和物理残差作为 PINN/physics-informed loss 的校验项，而不是把 PINN 写成替代高保真的万能模型。"
        ),
    },
    {
        "text": (
            "针对 reward 和搜索策略，可以把当前单一加权 reward 拆成“硬约束 + 多目标排序 + 代理可信度”。S1-46 的 constrained policy optimization 提醒我们，温度上限、体积、间隙、外径、电连续性和寿命下限更适合作为 cost/constraint，而不是全部塞进一个标量奖励；S1-45 和 S1-41 支撑 Pareto/epsilon-constraint，把 0-3 um 外逃辐射、寿命、遮挡、制造复杂度和不确定性分开评价；S1-01、S1-16、S1-17 可用于热启动，让 RL 从 trusted seed 和粗筛候选附近精修，减少随机探索成本。"
        ),
    },
    {
        "text": (
            "针对结构空间单一，可以借中心线图和热路径文献扩展候选族。短期可增加变 pitch、变半径、双热岛、双股/反向双螺旋和外螺旋 + 少量支撑；中期可借 S1-35、S1-36、S1-37 把中心线、线段、支撑、分支和可见关系编码为图，并用 GNN 预测局部温度/遮挡/热路径；长期可借 S1-42、S1-43、S3-19、S3-22 探索分支热路径、多材料支撑和层级/微结构发射率调控。关键是每一种结构扩展都必须同步检查电连续性、最小间隙、自交、体积守恒和外逃可见性。"
        ),
    },
    {
        "style": "heading",
        "text": "1.4.4 重新组合后的可行方案",
    },
    {
        "text": (
            "方案 A：稳健论文闭环版。以现有外螺旋和候选池为底座，把 FirstOrder、RDSF/radiosity、ray escape、line-network 和 MAPDL-anchor 明确分层，形成“快速代理筛选 -> 中保真遮挡/热路径审计 -> 少量高保真锚点 -> 残差回写”的流程。该方案主要借 S1-01、S1-07、S2-02、S1-46 和 S1-45。优点是最贴近已有内容，最快能写成论文方法；不足是结构创新仍受现有 open-cage 语法限制，时域目标仍较轻。"
        ),
    },
    {
        "text": (
            "方案 B：辐射边界与遮挡优先版。把 self-shadow、escape factor、radiosity zero-row risk、ray blocked fraction 和外逃边界作为核心贡献来写，每个候选都必须通过可见性和辐射边界审计，再进入寿命或高保真复核。该方案主要借 S3-11、S3-12、S3-13、S2-03 和 S2-04。优点是最能区分本项目与普通热沉/天线 RL；不足是快速遮挡计算和 MAPDL/中保真结果的一致性需要补强。"
        ),
    },
    {
        "text": (
            "方案 C：轻量时域寿命版。暂不声称完成严格 space-time TO，而是把现有 ConstantVoltage/MAPDL-anchor 退化曲线前移到候选排序：引入全寿命 0-3 um 外逃能量、峰值温度、超温时间、失效控制层、20% 退缩裕度和寿命下限。该方案主要借 S3-05、S3-07、S3-09、S3-10 和 S3-14。优点是能正面回应“为什么相关拓扑优化不加时域”的问题；不足是计算成本高，短期只能对代表候选做时域复核和少量降阶。"
        ),
    },
    {
        "text": (
            "方案 D：场级代理 + 主动采样版。用已有候选池、ray/line-network/RDSF 输出和 MAPDL 锚点建立小样本数据集，训练轻量残差模型或 GNN/DeepONet/FNO 代理，使其输出场级结果和不确定性；RL 或候选池排序时，对高不确定且高潜力的结构优先补锚点。该方案主要借 S1-05、S1-06、S1-34、S1-35、S1-36、S1-37、S2-01 和 S1-23。优点是能系统解决代理假最优；不足是需要数据治理和多轮复核，不适合马上承诺大规模高精度。"
        ),
    },
    {
        "text": (
            "方案 E：centerline graph grammar 拓扑扩展版。把单外螺旋扩展为中心线图语法，允许变 pitch、变半径、双股/反向双螺旋、局部支撑、稀疏分支、开窗壳或少量翅片，并把节点/边特征与电连接、导热、辐射可见性和制造约束绑定。该方案主要借 S1-09、S1-35 至 S1-37、S1-42、S1-43、S1-44、S3-19 和 S3-22。优点是能突破单一形态；不足是语法设计决定搜索上限，必须防止结构自由度增加后重新出现细颈、电学捷径和内遮挡假收益。"
        ),
    },
    {
        "red": True,
        "text": (
            "综合建议采用“先 A，叠加 B 和 C，再逐步接入 D，最后用 E 扩展结构空间”的组合路线。也就是说，近期不要把七个方向平均铺开，而应先把现有工程闭环写扎实：承认代理 + RL + 拓扑优化已有文献基础，用辐射边界/遮挡和轻量时域寿命形成自己的物理差异，再用场级代理、主动采样和中心线图语法逐步补足不足。这样既不夸大当前成果，也能把比赛已有内容自然升级为后续论文的几条可执行研究路线。"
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

    start = next(i for i, p in enumerate(paragraphs) if p.text.startswith("1.4 后续推荐方案"))
    end = next(i for i, p in enumerate(paragraphs[start + 1 :], start + 1) if p.text.startswith("二、调整后思路②"))
    old_block = paragraphs[start:end]
    anchor = paragraphs[end]
    heading_style = paragraphs[start].style

    for item in NEW_SECTION:
        style = heading_style if item.get("style") == "heading" else None
        insert_before(anchor, item["text"], style=style, red=item.get("red", False))

    for p in old_block:
        p._element.getparent().remove(p._element)

    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
