import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
import torch

from src.data.inkml import parse_inkml, render_traces_mask
from src.data.preprocess import preprocess_image
from src.model.math_ocr import MathRecognizer
from src.tokenizer.latex_tokenizer import SPECIAL_TOKENS, LatexTokenizer, detokenize
from src.tokenizer.skeleton import skeleton_to_latex


def run_onnx_pair(tensor, enc_path, dec_path, tokenizer, max_len=128):
    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
    mem = enc.run(None, {"images": tensor[np.newaxis, ...]})[0]
    tgt = np.full((1, max_len), tokenizer.pad_id, dtype=np.int64)
    tgt[0, 0] = tokenizer.sos_id

    b_open, b_close = tokenizer.token_to_id["{"], tokenizer.token_to_id["}"]
    l_del = {tokenizer.token_to_id["\\left("], tokenizer.token_to_id["\\left["]}
    r_del = {tokenizer.token_to_id["\\right)"], tokenizer.token_to_id["\\right]"]}
    bd = ld = 0
    toks = []

    for step in range(max_len - 1):
        logits = dec.run(None, {"memory": mem, "tgt_ids": tgt})[0][0, step]
        if bd > 0 or ld > 0:
            logits[tokenizer.eos_id] = -1e9
        if bd == 0:
            logits[b_close] = -1e9
        if ld == 0:
            for rid in r_del:
                logits[rid] = -1e9
        nid = int(np.argmax(logits))
        if nid == tokenizer.eos_id:
            break
        tgt[0, step + 1] = nid
        if nid == b_open: bd += 1
        elif nid == b_close: bd = max(0, bd - 1)
        elif nid in l_del: ld += 1
        elif nid in r_del: ld = max(0, ld - 1)
        t = tokenizer.id_to_token.get(nid, "[UNK]")
        if t not in SPECIAL_TOKENS:
            toks.append(t)
    return toks


def main():
    tokenizer = LatexTokenizer()
    ckpt = torch.load(ROOT / "checkpoints" / "best_ckpt.pt", map_location="cpu")
    model = MathRecognizer(vocab_size=len(ckpt["vocab"]), pad_id=tokenizer.pad_id, max_seq_len=128)
    model.load_state_dict(ckpt["model"])
    model.eval()

    onnx_dir = ROOT / "exported_onnx"
    paths = sorted((ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt" / "test").glob("*.inkml"))[:15]

    mismatches = 0
    for i, p in enumerate(paths, start=1):
        sample = parse_inkml(p)
        tensor = preprocess_image(255 - render_traces_mask(sample.traces, thickness=2.5))
        pred_ids, _ = model.generate(
            torch.from_numpy(tensor).unsqueeze(0),
            sos_id=tokenizer.sos_id,
            eos_id=tokenizer.eos_id,
            brace_open_id=tokenizer.token_to_id["{"],
            brace_close_id=tokenizer.token_to_id["}"],
            left_delim_ids=(tokenizer.token_to_id["\\left("], tokenizer.token_to_id["\\left["]),
            right_delim_ids=(tokenizer.token_to_id["\\right)"], tokenizer.token_to_id["\\right]"]),
            max_len=128,
        )
        pt_toks = [tokenizer.id_to_token[x] for x in pred_ids[0].tolist() if x != tokenizer.eos_id and tokenizer.id_to_token[x] not in SPECIAL_TOKENS]
        # Stop at first EOS properly
        pt_toks = []
        for x in pred_ids[0].tolist():
            if x == tokenizer.eos_id: break
            t = tokenizer.id_to_token[x]
            if t not in SPECIAL_TOKENS: pt_toks.append(t)

        fp32_toks = run_onnx_pair(tensor, onnx_dir / "encoder_fp32.onnx", onnx_dir / "decoder_fp32.onnx", tokenizer)
        pt_s, fp32_s = detokenize(pt_toks), detokenize(fp32_toks)
        same = pt_s == fp32_s
        if not same:
            mismatches += 1
            print(f"[{i:02d}] MISMATCH! PT: {pt_s} | FP32_ONNX: {fp32_s}")
        else:
            print(f"[{i:02d}] EXACT MATCH ({pt_s})")

    print(f"\nPyTorch vs FP32 ONNX mismatches: {mismatches}/15")


if __name__ == "__main__":
    main()