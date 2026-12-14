import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.inkml import parse_inkml

TOKEN_RE = re.compile(r"\\[a-zA-Z]+|\\[^a-zA-Z\s]|\S")


def tokenize_basic(latex: str) -> list[str]:
    return TOKEN_RE.findall(latex)


def main():
    excerpt_dir = ROOT / "data" / "excerpt"
    files = sorted(excerpt_dir.rglob("*.inkml"))

    token_counts = Counter()
    lengths = []
    has_norm_label = 0
    plain_funcs = Counter()

    for p in files:
        # Quick check for normalizedLabel vs label
        tree = ET.parse(p)
        anns = {
            e.attrib.get("type", ""): (e.text or "").strip()
            for e in tree.getroot()
            if e.tag.endswith("annotation")
        }
        if "normalizedLabel" in anns:
            has_norm_label += 1

        sample = parse_inkml(p)
        toks = tokenize_basic(sample.label)
        token_counts.update(toks)
        lengths.append(len(toks))

        for fn in ("sin", "cos", "tan", "log", "ln", "exp", "lim"):
            if re.search(rf"(?<!\\)\b{fn}\b", sample.label):
                plain_funcs[fn] += 1

    print(f"Scanned {len(files)} files (normalizedLabel present in {has_norm_label} files)")
    print(f"Unique atomic tokens found: {len(token_counts)}")
    print(f"Token length -> min: {min(lengths)}, avg: {sum(lengths)/len(lengths):.1f}, max: {max(lengths)}")
    print(f"Un-backslashed function words found: {dict(plain_funcs)}")
    print("\nAll tokens sorted by frequency:")
    for tok, cnt in token_counts.most_common():
        print(f"  {tok:<14} {cnt}")


if __name__ == "__main__":
    main()