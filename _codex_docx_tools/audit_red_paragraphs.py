import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def paragraph_text(paragraph):
    return "".join(node.text or "" for node in paragraph.iter(W + "t"))


def paragraph_has_red(paragraph):
    for run in paragraph.iter(W + "r"):
        color = run.find(".//" + W + "color")
        value = (color.get(W + "val") if color is not None else "") or ""
        if value.lower() in {"ff0000", "red"}:
            return True
    return False


def main():
    docx_path = Path(sys.argv[1])
    min_index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    with zipfile.ZipFile(docx_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))

    for i, paragraph in enumerate(root.iter(W + "p")):
        text = paragraph_text(paragraph)
        if i >= min_index and text.strip() and paragraph_has_red(paragraph):
            print(f"{i:04d}: {text}")


if __name__ == "__main__":
    main()
