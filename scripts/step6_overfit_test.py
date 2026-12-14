import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import MathWritingDataset
from src.model.math_ocr import MathRecognizer
from src.tokenizer.latex_tokenizer import LatexTokenizer


def make_collate_fn(pad_id: int):
    def collate(batch):
        images, seqs = zip(*batch)
        imgs = torch.stack(images, dim=0)
        tokens = torch.stack(seqs, dim=0)
        # Trim unused trailing [PAD] across this batch to speed up CPU decoder
        non_pad = (tokens != pad_id).sum(dim=0)
        max_t = max(int(non_pad.nonzero(as_tuple=False).max().item()) + 1, 2)
        return imgs, tokens[:, :max_t]
    return collate


def main():
    torch.manual_seed(42)
    tokenizer = LatexTokenizer()

    train_dir = ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt" / "train"
    paths = sorted(train_dir.glob("*.inkml"))[:16]

    print("Caching 16 excerpt samples in RAM for fast CPU sanity overfit test...")
    ds = MathWritingDataset(
        paths,
        tokenizer=tokenizer,
        max_seq_len=128,
        augment=False,
        cache_in_ram=True,
    )
    print(f"Loaded {len(ds)} samples.")

    loader = DataLoader(
        ds,
        batch_size=8,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_id),
    )

    model = MathRecognizer(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        max_seq_len=128,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} ({total_params / 1e6:.2f}M)\n")

    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    preview_indices = [0, 1, 2]
    brace_open = tokenizer.token_to_id["{"]
    brace_close = tokenizer.token_to_id["}"]
    left_delims = (tokenizer.token_to_id["\\left("], tokenizer.token_to_id["\\left["])
    right_delims = (tokenizer.token_to_id["\\right)"], tokenizer.token_to_id["\\right]"])

    max_epochs = 25
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        steps = 0

        for images, token_ids in loader:
            tgt_in = token_ids[:, :-1]
            tgt_out = token_ids[:, 1:]

            logits = model(images, tgt_in)
            loss = criterion(logits.reshape(-1, tokenizer.vocab_size), tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        dt = time.time() - t0
        print(f"Epoch {epoch:02d}/{max_epochs} | Loss: {avg_loss:.4f} | Time: {dt:.1f}s")

        if epoch % 5 == 0 or avg_loss < 0.08:
            exact = 0
            print("  --- Sample Predictions ---")
            for idx in preview_indices:
                img, target_ids = ds[idx]
                pred_ids, _ = model.generate(
                    img.unsqueeze(0),
                    sos_id=tokenizer.sos_id,
                    eos_id=tokenizer.eos_id,
                    brace_open_id=brace_open,
                    brace_close_id=brace_close,
                    left_delim_ids=left_delims,
                    right_delim_ids=right_delims,
                    max_len=64,
                )
                target_str = tokenizer.decode(target_ids.tolist())
                pred_str = tokenizer.decode(pred_ids[0].tolist())
                if pred_str == target_str:
                    exact += 1
                print(f"  [{idx}] Target: {target_str}")
                print(f"      Pred:   {pred_str}")
            print()
            if exact == len(preview_indices) and avg_loss < 0.10:
                print("Sanity overfit PASSED! Model memorized equations cleanly.")
                break


if __name__ == "__main__":
    main()