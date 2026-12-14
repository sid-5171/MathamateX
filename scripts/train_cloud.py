import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import MathWritingDataset
from src.eval.metrics import evaluate_predictions
from src.model.math_ocr import MathRecognizer
from src.tokenizer.latex_tokenizer import SPECIAL_TOKENS, LatexTokenizer
from src.tokenizer.skeleton import PRESERVED_TOKENS


def make_collate_fn(pad_id: int):
    def collate(batch):
        images, seqs = zip(*batch)
        imgs = torch.stack(images, dim=0)
        tokens = torch.stack(seqs, dim=0)
        non_pad = (tokens != pad_id).sum(dim=0)
        max_t = max(int(non_pad.nonzero(as_tuple=False).max().item()) + 1, 2)
        return imgs, tokens[:, :max_t]
    return collate


def ids_to_tokens(ids: list[int], tokenizer: LatexTokenizer) -> list[str]:
    toks = []
    for idx in ids:
        if idx == tokenizer.eos_id:
            break
        tok = tokenizer.id_to_token.get(int(idx), "[UNK]")
        if tok not in SPECIAL_TOKENS:
            toks.append(tok)
    return toks


@torch.no_grad()
def validate(
    model: MathRecognizer,
    val_loader: DataLoader,
    val_ds: MathWritingDataset,
    tokenizer: LatexTokenizer,
    criterion: nn.Module,
    device: torch.device,
    eval_samples: int = 200,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    steps = 0
    for images, token_ids in val_loader:
        images = images.to(device, non_blocking=True)
        token_ids = token_ids.to(device, non_blocking=True)
        logits = model(images, token_ids[:, :-1])
        loss = criterion(logits.reshape(-1, tokenizer.vocab_size), token_ids[:, 1:].reshape(-1))
        total_loss += loss.item()
        steps += 1

    # Subsample greedy decoding for TER / Exact / Skeleton metrics
    n_eval = min(eval_samples, len(val_ds))
    brace_open = tokenizer.token_to_id["{"]
    brace_close = tokenizer.token_to_id["}"]
    left_delims = (tokenizer.token_to_id["\\left("], tokenizer.token_to_id["\\left["])
    right_delims = (tokenizer.token_to_id["\\right)"], tokenizer.token_to_id["\\right]"])

    pred_lists, ref_lists = [], []
    batch_imgs, batch_refs = [], []
    for idx in range(n_eval):
        img, ref_ids = val_ds[idx]
        batch_imgs.append(img)
        batch_refs.append(ref_ids.tolist())
        if len(batch_imgs) == 32 or idx == n_eval - 1:
            imgs_t = torch.stack(batch_imgs, dim=0).to(device)
            pred_ids, _ = model.generate(
                imgs_t,
                sos_id=tokenizer.sos_id,
                eos_id=tokenizer.eos_id,
                brace_open_id=brace_open,
                brace_close_id=brace_close,
                left_delim_ids=left_delims,
                right_delim_ids=right_delims,
                max_len=128,
            )
            for p_row, r_row in zip(pred_ids.cpu().tolist(), batch_refs):
                pred_lists.append(ids_to_tokens(p_row, tokenizer))
                ref_lists.append(ids_to_tokens(r_row, tokenizer))
            batch_imgs.clear()
            batch_refs.clear()

    metrics = evaluate_predictions(pred_lists, ref_lists)
    metrics["val_loss"] = total_loss / max(steps, 1)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="MathamateX Training")
    parser.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt"))
    parser.add_argument("--save_dir", type=str, default=str(ROOT / "checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--include_synthetic", action="store_true")
    parser.add_argument("--eval_samples", type=int, default=200)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--dry_run", action="store_true", help="Fast 1-epoch local CPU sanity test")
    parser.add_argument("--structure_weight", type=float, default=1.0, help="Extra loss weight for structural tokens")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | AMP: {use_amp}")

    tokenizer = LatexTokenizer()
    train_paths = sorted((data_dir / "train").glob("*.inkml"))
    if args.include_synthetic and (data_dir / "synthetic").exists():
        train_paths += sorted((data_dir / "synthetic").glob("*.inkml"))
    val_paths = sorted((data_dir / "valid").glob("*.inkml"))

    if args.dry_run:
        train_paths = train_paths[:16]
        val_paths = val_paths[:8]
        args.epochs = 1
        args.batch_size = 8
        args.num_workers = 0
        args.eval_samples = 8

    print(f"Indexing {len(train_paths)} train & {len(val_paths)} valid files...")
    def worker_init_fn(worker_id: int):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_info.dataset.rng = np.random.default_rng(42 + worker_id)

    cache_dir = None if args.dry_run else save_dir
    train_ds = MathWritingDataset(
        train_paths,
        tokenizer,
        max_seq_len=128,
        augment=True,
        index_cache_path=(cache_dir / "train_index.json") if cache_dir else None,
    )
    val_ds = MathWritingDataset(
        val_paths,
        tokenizer,
        max_seq_len=128,
        augment=False,
        index_cache_path=(cache_dir / "val_index.json") if cache_dir else None,
    )
    print(f"Ready -> Train: {len(train_ds)} | Valid: {len(val_ds)}")

    collate = make_collate_fn(tokenizer.pad_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate,
    )

    model = MathRecognizer(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        max_seq_len=128,
    ).to(device)

    loss_weights = torch.ones(tokenizer.vocab_size, dtype=torch.float32, device=device)
    if args.structure_weight != 1.0:
        for tok in PRESERVED_TOKENS | {"\\partial"}:
            if tok in tokenizer.token_to_id:
                loss_weights[tokenizer.token_to_id[tok]] = args.structure_weight
        print(f"Structure loss boost active: {args.structure_weight}x on structural tokens")

    criterion = nn.CrossEntropyLoss(
        weight=loss_weights,
        ignore_index=tokenizer.pad_id,
        label_smoothing=0.1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = max(int(0.05 * total_steps), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_ter = float("inf")
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_ter = ckpt.get("best_ter", best_ter)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        for step, (images, token_ids) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            token_ids = token_ids.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images, token_ids[:, :-1])
                loss = criterion(
                    logits.reshape(-1, tokenizer.vocab_size),
                    token_ids[:, 1:].reshape(-1),
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss += loss.item()
            if step % 200 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch:02d} [{step}/{len(train_loader)}] "
                    f"loss={train_loss / step:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                )

        metrics = validate(
            model, val_loader, val_ds, tokenizer, criterion, device, eval_samples=args.eval_samples
        )
        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"train_loss={train_loss / max(len(train_loader), 1):.4f} | "
            f"val_loss={metrics['val_loss']:.4f} | "
            f"TER={metrics['ter']:.3f} | "
            f"Exact={metrics['exact_match']*100:.1f}% | "
            f"Skeleton={metrics['skeleton_match']*100:.1f}%"
        )

        ckpt_data = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_ter": best_ter,
            "vocab": tokenizer.vocab,
        }
        torch.save(ckpt_data, save_dir / "last_ckpt.pt")
        if metrics["ter"] < best_ter:
            best_ter = metrics["ter"]
            ckpt_data["best_ter"] = best_ter
            torch.save(ckpt_data, save_dir / "best_ckpt.pt")
            print(f"  -> Saved new best_ckpt.pt (TER={best_ter:.3f})")


if __name__ == "__main__":
    main()