import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import onnxruntime as ort

from src.data.inkml import parse_inkml, render_traces_mask
from src.data.preprocess import preprocess_image
from src.tokenizer.latex_tokenizer import SPECIAL_TOKENS, LatexTokenizer, detokenize
from src.tokenizer.skeleton import hybrid_to_latex, skeleton_to_latex


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def run_onnx_inference(
    img_tensor: np.ndarray,
    onnx_dir: Path,
    tokenizer: LatexTokenizer,
    max_len: int = 128,
) -> tuple[list[str], list[float]]:
    enc_sess = ort.InferenceSession(str(onnx_dir / "encoder_fp32.onnx"), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(onnx_dir / "decoder_int8.onnx"), providers=["CPUExecutionProvider"])

    memory = enc_sess.run(None, {"images": img_tensor[np.newaxis, ...]})[0]

    tgt_ids = np.full((1, max_len), tokenizer.pad_id, dtype=np.int64)
    tgt_ids[0, 0] = tokenizer.sos_id

    brace_open = tokenizer.token_to_id["{"]
    brace_close = tokenizer.token_to_id["}"]
    left_delims = {tokenizer.token_to_id["\\left("], tokenizer.token_to_id["\\left["]}
    right_delims = {tokenizer.token_to_id["\\right)"], tokenizer.token_to_id["\\right]"]}

    brace_depth = 0
    lr_depth = 0
    pred_tokens: list[str] = []
    pred_probs: list[float] = []

    for step in range(max_len - 1):
        logits = dec_sess.run(None, {"memory": memory, "tgt_ids": tgt_ids})[0][0, step]

        if brace_depth > 0 or lr_depth > 0:
            logits[tokenizer.eos_id] = -1e9
        if brace_depth == 0:
            logits[brace_close] = -1e9
        if lr_depth == 0:
            for rid in right_delims:
                logits[rid] = -1e9

        probs = softmax(logits)
        next_id = int(np.argmax(probs))
        next_prob = float(probs[next_id])

        if next_id == tokenizer.eos_id:
            break

        tgt_ids[0, step + 1] = next_id
        if next_id == brace_open:
            brace_depth += 1
        elif next_id == brace_close:
            brace_depth = max(0, brace_depth - 1)
        elif next_id in left_delims:
            lr_depth += 1
        elif next_id in right_delims:
            lr_depth = max(0, lr_depth - 1)

        tok = tokenizer.id_to_token.get(next_id, "[UNK]")
        if tok not in SPECIAL_TOKENS:
            pred_tokens.append(tok)
            pred_probs.append(next_prob)

    return pred_tokens, pred_probs


def main():
    parser = argparse.ArgumentParser(description="MathamateX On-Device ONNX Predictor")
    parser.add_argument("--image", type=str, default="", help="Path to camera photo (.png/.jpg)")
    parser.add_argument("--inkml", type=str, default="", help="Optional .inkml test file")
    parser.add_argument("--onnx_dir", type=str, default=str(ROOT / "exported_onnx"))
    parser.add_argument("--threshold", type=float, default=0.75)
    args = parser.parse_args()

    tokenizer = LatexTokenizer()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        ground_truth = "(camera photo)"
    else:
        inkml_path = Path(args.inkml) if args.inkml else sorted(
            (ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt" / "test").glob("*.inkml")
        )[0]
        sample = parse_inkml(inkml_path)
        img = 255 - render_traces_mask(sample.traces, thickness=2.5)
        ground_truth = sample.label

    tensor = preprocess_image(img)
    tokens, probs = run_onnx_inference(tensor, Path(args.onnx_dir), tokenizer)

    print(f"Ground Truth:       {ground_truth}")
    print(f"Full LaTeX Mode:    {detokenize(tokens)}")
    print(f"Structure Skeleton: {skeleton_to_latex(tokens)}")
    print(f"Hybrid (p<{args.threshold:.2f}):    {hybrid_to_latex(tokens, probs, threshold=args.threshold)}")


if __name__ == "__main__":
    main()