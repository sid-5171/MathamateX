import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.inkml import parse_inkml
from src.tokenizer.latex_tokenizer import LatexTokenizer
from src.tokenizer.skeleton import hybrid_to_latex, skeleton_to_latex


def test_tokenizer_roundtrip():
    tok = LatexTokenizer()
    print(f"\nVocab size: {tok.vocab_size}")
    assert 180 <= tok.vocab_size <= 250

    expr = r"\int_{0}^{\pi} \frac{\sin(x)}{\sqrt{x^{3}+1}} \, dx"
    ids = tok.encode(expr)
    decoded = tok.decode(ids)
    assert decoded == r"\int_{0}^{\pi}\frac{\sin(x)}{\sqrt{x^{3}+1}}\,dx"


def test_plain_function_normalization():
    tok = LatexTokenizer()
    tokens = tok.tokenize(r"log\frac{x}{2}+sin(x)")
    assert "\\log" in tokens
    assert "\\sin" in tokens


def test_structure_skeleton_nested_fraction():
    tok = LatexTokenizer()
    tokens = tok.tokenize(r"\frac{1}{\sqrt{x^{3} + y^{2}}}")
    assert skeleton_to_latex(tokens) == r"\frac{\square}{\sqrt{\square^{\square}+\square^{\square}}}"


def test_structure_skeleton_multidigit_and_integral():
    tok = LatexTokenizer()
    tokens = tok.tokenize(r"\int_{0}^{12} \frac{\sin(x)}{2x + 35} \, dx")
    skel = skeleton_to_latex(tokens)
    assert skel == r"\int_{\square}^{\square}\frac{\sin(\square)}{\square+\square}\,d\square"


def test_hybrid_confidence_mode():
    tok = LatexTokenizer()
    tokens = tok.tokenize(r"\frac{x}{3}")
    # Tokens: ['\frac', '{', 'x', '}', '{', '3', '}']
    probs = [0.99, 0.99, 0.42, 0.99, 0.99, 0.95, 0.99]
    hybrid = hybrid_to_latex(tokens, probs, threshold=0.75)
    assert hybrid == r"\frac{\square}{3}"


def test_zero_unk_across_excerpt():
    tok = LatexTokenizer()
    excerpt_dir = ROOT / "data" / "excerpt"
    files = sorted(excerpt_dir.rglob("*.inkml"))
    assert len(files) == 500

    unk_examples = []
    for p in files:
        sample = parse_inkml(p)
        ids = tok.encode(sample.label)
        if tok.unk_id in ids:
            unk_examples.append((p.name, sample.label))

    assert not unk_examples, f"Found [UNK] in files: {unk_examples[:5]}"