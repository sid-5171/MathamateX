import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.predict import run_onnx_inference
from src.data.inkml import parse_inkml, render_traces_mask
from src.data.preprocess import preprocess_image
from src.tokenizer.latex_tokenizer import LatexTokenizer, detokenize
from src.tokenizer.skeleton import skeleton_to_latex


def main():
    tokenizer = LatexTokenizer()
    onnx_dir = ROOT / "exported_onnx"
    test_dir = ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt" / "test"
    paths = sorted(test_dir.glob("*.inkml"))[:15]

    exact_hits = 0
    skel_hits = 0

    for i, p in enumerate(paths, start=1):
        sample = parse_inkml(p)
        img = 255 - render_traces_mask(sample.traces, thickness=2.5)
        tensor = preprocess_image(img)

        pred_toks, _ = run_onnx_inference(tensor, onnx_dir, tokenizer)
        ref_toks = tokenizer.tokenize(sample.label)

        pred_latex = detokenize(pred_toks)
        ref_latex = detokenize(ref_toks)
        pred_skel = skeleton_to_latex(pred_toks)
        ref_skel = skeleton_to_latex(ref_toks)

        is_exact = pred_latex == ref_latex
        is_skel = pred_skel == ref_skel
        exact_hits += int(is_exact)
        skel_hits += int(is_skel)

        status = "EXACT" if is_exact else ("SKEL_OK" if is_skel else "MISS")
        print(f"[{i:02d}] {status}")
        print(f"  Ref LaTeX:  {ref_latex}")
        print(f"  Pred LaTeX: {pred_latex}")
        if not is_skel:
            print(f"  Ref Skel:   {ref_skel}")
            print(f"  Pred Skel:  {pred_skel}")
        print()

    print(f"Score on 15 test samples -> Exact: {exact_hits}/15 | Skeleton: {skel_hits}/15")


if __name__ == "__main__":
    main()