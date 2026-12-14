import argparse
import inspect
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

from src.model.math_ocr import MathRecognizer
from src.tokenizer.latex_tokenizer import LatexTokenizer


class EncoderONNX(nn.Module):
    def __init__(self, model: MathRecognizer):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(images)


class StaticDecoderONNX(nn.Module):
    """Static seq_len=128 decoder wrapper for mobile-friendly ONNX export."""
    def __init__(self, model: MathRecognizer):
        super().__init__()
        self.model = model

    def forward(self, memory: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        return self.model.decode_tokens(memory, tgt_ids)


def _onnx_export(module: nn.Module, args: tuple, path: Path, **kwargs):
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(path), opset_version=17, **kwargs)


def export_and_quantize(ckpt_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = LatexTokenizer()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    vocab_size = len(ckpt["vocab"]) if "vocab" in ckpt else tokenizer.vocab_size

    model = MathRecognizer(vocab_size=vocab_size, pad_id=tokenizer.pad_id, max_seq_len=128)
    model.load_state_dict(ckpt["model"])
    model.eval()

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_fp32.onnx"
    enc_int8 = out_dir / "encoder_int8.onnx"
    dec_int8 = out_dir / "decoder_int8.onnx"

    dummy_img = torch.randn(1, 1, 160, 640)
    dummy_mem = torch.randn(1, 1600, 256)
    dummy_tgt = torch.zeros(1, 128, dtype=torch.long)

    print("Exporting encoder (opset 17)...")
    _onnx_export(
        EncoderONNX(model),
        (dummy_img,),
        enc_fp32,
        input_names=["images"],
        output_names=["memory"],
    )

    print("Exporting static-128 decoder (opset 17)...")
    _onnx_export(
        StaticDecoderONNX(model),
        (dummy_mem, dummy_tgt),
        dec_fp32,
        input_names=["memory", "tgt_ids"],
        output_names=["logits"],
    )

    print("Applying dynamic INT8 quantization to Decoder (keeping CNN Encoder FP32 for accuracy)...")
    quantize_dynamic(
        str(dec_fp32),
        str(dec_int8),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )

    enc_mb = enc_fp32.stat().st_size / 1e6
    dec_mb = dec_int8.stat().st_size / 1e6
    total_mb = enc_mb + dec_mb
    print(f"\nSizes -> Encoder FP32: {enc_mb:.2f} MB | Decoder INT8: {dec_mb:.2f} MB | Total: {total_mb:.2f} MB")

    # CPU Latency Benchmark
    sess_opts = ort.SessionOptions()
    enc_sess = ort.InferenceSession(str(enc_fp32), sess_opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_int8), sess_opts, providers=["CPUExecutionProvider"])

    img_np = np.random.randn(1, 1, 160, 640).astype(np.float32)
    tgt_np = np.full((1, 128), tokenizer.pad_id, dtype=np.int64)
    tgt_np[0, 0] = tokenizer.sos_id

    # Warmup
    mem = enc_sess.run(None, {"images": img_np})[0]
    _ = dec_sess.run(None, {"memory": mem, "tgt_ids": tgt_np})

    t0 = time.perf_counter()
    for _ in range(5):
        mem = enc_sess.run(None, {"images": img_np})[0]
    enc_ms = ((time.perf_counter() - t0) / 5) * 1000

    t0 = time.perf_counter()
    for _ in range(20):
        _ = dec_sess.run(None, {"memory": mem, "tgt_ids": tgt_np})
    dec_step_ms = ((time.perf_counter() - t0) / 20) * 1000

    print(f"CPU Latency -> Encoder: {enc_ms:.1f} ms | Decoder (per token): {dec_step_ms:.1f} ms")
    print(f"Estimated ~20-token equation on laptop CPU: {enc_ms + 20 * dec_step_ms:.0f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints" / "best_ckpt.pt"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "exported_onnx"))
    args = parser.parse_args()
    export_and_quantize(Path(args.ckpt), Path(args.out_dir))


if __name__ == "__main__":
    main()