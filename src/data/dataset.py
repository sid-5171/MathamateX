import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.camera_sim import simulate_camera_photo
from src.data.inkml import parse_inkml, perturb_traces, render_traces_mask
from src.data.preprocess import preprocess_image
from src.tokenizer.latex_tokenizer import LatexTokenizer


class MathWritingDataset(Dataset):
    def __init__(
        self,
        inkml_paths: list[Path],
        tokenizer: LatexTokenizer,
        max_seq_len: int = 128,
        augment: bool = True,
        cache_in_ram: bool = False,
        index_cache_path: str | Path | None = None,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.augment = augment
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.samples: list[tuple[Path, list[int]]] = []
        self.skipped = 0

        cache_file = Path(index_cache_path) if index_cache_path else None
        if cache_file and cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.samples = [(Path(p), ids) for p, ids in raw["samples"]]
            self.skipped = raw.get("skipped", 0)
        else:
            for p in tqdm(inkml_paths, desc="Indexing InkML", leave=False):
                sample = parse_inkml(p)
                if not sample.traces or not sample.label:
                    self.skipped += 1
                    continue
                ids = tokenizer.encode(sample.label, add_special_tokens=True)
                if len(ids) > max_seq_len:
                    self.skipped += 1
                    continue
                self.samples.append((p, ids))

            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "samples": [[str(p), ids] for p, ids in self.samples],
                            "skipped": self.skipped,
                        },
                        f,
                    )

        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if cache_in_ram:
            for idx in range(len(self.samples)):
                self._cache[idx] = self._load_item(idx)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_item(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, ids = self.samples[idx]
        sample = parse_inkml(path)

        if self.augment:
            traces = perturb_traces(sample.traces, self.rng)
            thickness = float(self.rng.uniform(1.5, 4.5))
            ink_mask = render_traces_mask(traces, thickness=thickness)
            photo = simulate_camera_photo(ink_mask, self.rng)
        else:
            ink_mask = render_traces_mask(sample.traces, thickness=2.5)
            photo = 255 - ink_mask

        img_np = preprocess_image(photo)
        padded_ids = ids + [self.tokenizer.pad_id] * (self.max_seq_len - len(ids))

        return (
            torch.from_numpy(img_np),
            torch.tensor(padded_ids, dtype=torch.long),
        )

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx in self._cache:
            return self._cache[idx]
        return self._load_item(idx)