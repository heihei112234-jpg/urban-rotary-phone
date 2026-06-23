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


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: extract_docx.py <docx> <mode>")

    docx_path = Path(sys.argv[1])
    mode = sys.argv[2]
    with zipfile.ZipFile(docx_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
        names = set(zf.namelist())

    if mode == "paragraphs":
        for i, paragraph in enumerate(root.iter(W + "p")):
            text = paragraph_text(paragraph)
            if text.strip():
                print(f"{i:04d}: {text}")
        return

    if mode == "audit":
        red_runs = 0
        red_samples = []
        for run in root.iter(W + "r"):
            color = run.find(".//" + W + "color")
            value = (color.get(W + "val") if color is not None else "") or ""
            if value.lower() in {"ff0000", "red"}:
                red_runs += 1
                text = run_text(run)
                if text and len(red_samples) < 20:
                    red_samples.append(text)
        payload = {
            "paragraph_count": sum(1 for _ in root.iter(W + "p")),
            "red_runs": red_runs,
            "red_samples": red_samples,
            "comment_parts": sorted(name for name in names if "comment" in name.lower()),
            "commentRangeStart": sum(1 for _ in root.iter(W + "commentRangeStart")),
            "commentRangeEnd": sum(1 for _ in root.iter(W + "commentRangeEnd")),
            "commentReference": sum(1 for _ in root.iter(W + "commentReference")),
            "ins": sum(1 for _ in root.iter(W + "ins")),
            "del": sum(1 for _ in root.iter(W + "del")),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
