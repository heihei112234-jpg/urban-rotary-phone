import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def paragraph_text(paragraph):
    return "".join(node.text or "" for node in paragraph.iter(W + "t"))


def run_text(run):
    return "".join(node.text or "" for node in run.iter(W + "t"))


def load_paragraphs(path):
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    return list(root.iter(W + "p"))


def mode_blocks(args):
    if len(args) < 2:
        raise SystemExit("usage: select_docx_blocks.py blocks <docx> <id> [<id>...]")
    paragraphs = load_paragraphs(Path(args[0]))
    texts = [paragraph_text(p) for p in paragraphs]
    targets = args[1:]
    for target in targets:
        idx = next((i for i, text in enumerate(texts) if text.startswith(target)), None)
        if idx is None:
            print(f"\n### {target}\nNOT FOUND")
            continue
        block = []
        for text in texts[idx : idx + 12]:
            if text.strip():
                block.append(text.strip())
        print(f"\n### {target}")
        print("\n".join(block))


def mode_red(args):
    if len(args) != 3:
        raise SystemExit("usage: select_docx_blocks.py red <docx> <start_index> <end_index>")
    paragraphs = load_paragraphs(Path(args[0]))
    start = int(args[1])
    end = int(args[2])
    payload = []
    for i in range(start, min(end + 1, len(paragraphs))):
        p = paragraphs[i]
        text = paragraph_text(p)
        red_runs = []
        for run in p.iter(W + "r"):
            color = run.find(".//" + W + "color")
            value = (color.get(W + "val") if color is not None else "") or ""
            if value.lower() in {"ff0000", "red"}:
                rt = run_text(run)
                if rt:
                    red_runs.append(rt)
        payload.append(
            {
                "idx": i,
                "text": text,
                "red_run_count": len(red_runs),
                "red_samples": red_runs[:5],
            }
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def mode_styles(args):
    if len(args) != 3:
        raise SystemExit("usage: select_docx_blocks.py styles <docx> <start_index> <end_index>")
    paragraphs = load_paragraphs(Path(args[0]))
    start = int(args[1])
    end = int(args[2])
    payload = []
    for i in range(start, min(end + 1, len(paragraphs))):
        p = paragraphs[i]
        pstyle = p.find("./" + W + "pPr/" + W + "pStyle")
        payload.append(
            {
                "idx": i,
                "style": pstyle.get(W + "val") if pstyle is not None else None,
                "text": paragraph_text(p),
            }
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def mode_style_list(args):
    if len(args) != 1:
        raise SystemExit("usage: select_docx_blocks.py style-list <docx>")
    from docx import Document

    doc = Document(args[0])
    payload = []
    for style in doc.styles:
        if getattr(style, "type", None) and style.type == 1:
            payload.append({"style_id": style.style_id, "name": style.name})
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: select_docx_blocks.py <blocks|red> ...")
    mode = sys.argv[1]
    args = sys.argv[2:]
    if mode == "blocks":
        mode_blocks(args)
    elif mode == "red":
        mode_red(args)
    elif mode == "styles":
        mode_styles(args)
    elif mode == "style-list":
        mode_style_list(args)
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
