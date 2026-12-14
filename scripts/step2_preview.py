import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.data.camera_sim import simulate_camera_photo
from src.data.inkml import parse_inkml, perturb_traces, render_traces_mask
from src.data.preprocess import preprocess_image


def main():
    train_dir = ROOT / "data" / "excerpt" / "mathwriting-2024-excerpt" / "train"
    files = sorted(train_dir.glob("*.inkml"))[:6]
    if not files:
        raise FileNotFoundError(f"No .inkml files found in {train_dir}")

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(files), 3, figsize=(15, 2.6 * len(files)))

    for row, path in enumerate(files):
        sample = parse_inkml(path)
        perturbed = perturb_traces(sample.traces, rng)
        thickness = float(rng.uniform(1.5, 4.5))
        ink_mask = render_traces_mask(perturbed, thickness=thickness)
        photo = simulate_camera_photo(ink_mask, rng)
        tensor = preprocess_image(photo)

        assert tensor.shape == (1, 160, 640), f"Unexpected shape: {tensor.shape}"
        assert -1.001 <= tensor.min() <= tensor.max() <= 1.001

        vis_tensor = ((tensor[0] + 1.0) * 127.5).astype(np.uint8)

        axes[row, 0].imshow(255 - ink_mask, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"Clean Strokes: {sample.label[:38]}", fontsize=9)
        axes[row, 1].imshow(photo, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title("Simulated Phone Photo", fontsize=9)
        axes[row, 2].imshow(vis_tensor, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].set_title("Deterministic 160x640 Input", fontsize=9)

        for col in range(3):
            axes[row, col].axis("off")

        print(f"[{row+1}] label={sample.label!r} | tensor={tensor.shape} | range=[{tensor.min():.2f}, {tensor.max():.2f}]")

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "step2_preview.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved visual gallery to: {out_path}")


if __name__ == "__main__":
    main()