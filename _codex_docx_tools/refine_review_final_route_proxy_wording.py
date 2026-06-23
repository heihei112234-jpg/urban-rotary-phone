from pathlib import Path

from docx import Document


DOCX_PATH = Path("综述.docx")

REPLACEMENTS = {
    "调整后的三条思路应合成一个闭环：思路①负责外层结构搜索，证明代理 + RL + 拓扑优化框架已有并指出辐射寿命闭环缺口；思路②负责把 FirstOrder/RDSF/ray/line-network 升级为可校准场级代理，给思路①提供可信环境；思路③负责把寿命、蒸发、峰值温度和全时间域目标写进 reward 与高保真复核，避免只优化某一时刻的代理分数。":
    "调整后的三条思路应合成一个闭环：思路①负责外层结构搜索，证明代理 + RL + 拓扑优化框架已有并指出辐射寿命闭环缺口；思路②近期负责把 FirstOrder/RDSF/ray/line-network 升级为二阶多保真残差校准代理，给思路①提供校准后的评分、可信度和补锚点建议，中长期再发展为场级神经算子或中心线图代理；思路③负责把寿命、蒸发、峰值温度和全时间域目标写进 reward 与高保真复核，避免只优化某一时刻的代理分数。",
    "整体综述可收束为：先用第一梯度文献证明代理辅助 RL 拓扑/形状优化不是空白，再用第二梯度文献说明辐射相关已经有代理+RL、RL+辐射、ML+热发射器TO等局部进展，但没有完整高温辐射寿命闭环；随后用思路②文献说明如何构建可校准场级代理，用思路③文献说明为什么必须加入复合时间和寿命目标。这样主次清楚，创新点也更稳。":
    "整体综述可收束为：先用第一梯度文献证明代理辅助 RL 拓扑/形状优化不是空白，再用第二梯度文献说明辐射相关已经有代理+RL、RL+辐射、ML+热发射器TO等局部进展，但没有完整高温辐射寿命闭环；随后用思路②文献说明为什么当前应先做二阶多保真残差校准代理、再逐步走向场级神经算子或图代理，用思路③文献说明为什么必须加入复合时间和寿命目标。这样主次清楚，创新点也更稳。",
}


def main() -> None:
    doc = Document(DOCX_PATH)
    hit = 0
    for paragraph in doc.paragraphs:
        old_text = paragraph.text
        if old_text in REPLACEMENTS:
            first_run = paragraph.runs[0] if paragraph.runs else paragraph.add_run()
            for run in paragraph.runs:
                run.text = ""
            first_run.text = REPLACEMENTS[old_text]
            hit += 1
    if hit != len(REPLACEMENTS):
        raise RuntimeError(f"Expected {len(REPLACEMENTS)} replacements, made {hit}")
    doc.save(DOCX_PATH)


if __name__ == "__main__":
    main()
