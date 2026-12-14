from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np


@dataclass
class InkMLSample:
    label: str
    traces: list[np.ndarray]  # Each array has shape (N, 2) for (x, y)
    split_tag: str
    path: Path


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_inkml(path: str | Path) -> InkMLSample:
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()

    annotations: dict[str, str] = {}
    traces: list[np.ndarray] = []

    for elem in root:
        tag = _strip_ns(elem.tag)
        if tag == "annotation":
            ann_type = elem.attrib.get("type", "")
            annotations[ann_type] = (elem.text or "").strip()
        elif tag == "trace":
            raw = (elem.text or "").strip()
            if not raw:
                continue
            pts = []
            for pt_str in raw.split(","):
                parts = pt_str.strip().split()
                if len(parts) >= 2:
                    pts.append([float(parts[0]), float(parts[1])])
            if pts:
                traces.append(np.asarray(pts, dtype=np.float32))

    label = annotations.get("normalizedLabel") or annotations.get("label", "")
    split_tag = annotations.get("splitTagOriginal", path.parent.name)
    return InkMLSample(label=label, traces=traces, split_tag=split_tag, path=path)


def perturb_traces(
    traces: list[np.ndarray],
    rng: np.random.Generator,
    max_angle_deg: float = 5.0,
    scale_jitter: tuple[float, float] = (0.9, 1.1),
    elastic_strength: float = 0.03,
) -> list[np.ndarray]:
    """Apply slant/rotation, x/y scale jitter, and mild elastic warp to stroke coordinates."""
    if not traces:
        return traces

    all_pts = np.vstack(traces)
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    center = 0.5 * (min_xy + max_xy)
    span = np.maximum(max_xy - min_xy, 1.0)

    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    sx = rng.uniform(*scale_jitter)
    sy = rng.uniform(*scale_jitter)

    # Smooth low-frequency sinusoidal elastic warp coefficients
    freq_x = rng.uniform(1.0, 2.5)
    freq_y = rng.uniform(1.0, 2.5)
    phase_x = rng.uniform(0, 2 * np.pi)
    phase_y = rng.uniform(0, 2 * np.pi)
    amp = elastic_strength * float(np.max(span))

    out: list[np.ndarray] = []
    for t in traces:
        pts = t - center
        pts[:, 0] *= sx
        pts[:, 1] *= sy

        rx = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        ry = pts[:, 0] * sin_a + pts[:, 1] * cos_a

        nx = rx / span[0]
        ny = ry / span[1]
        dx = amp * np.sin(2 * np.pi * freq_x * ny + phase_x)
        dy = amp * np.sin(2 * np.pi * freq_y * nx + phase_y)

        warped = np.stack([rx + dx, ry + dy], axis=1) + center
        out.append(warped.astype(np.float32))
    return out


def render_traces_mask(
    traces: list[np.ndarray],
    target_height: int = 180,
    padding: int = 24,
    thickness: float = 2.5,
) -> np.ndarray:
    """Render InkML strokes as a clean uint8 ink mask (0 = background, 255 = ink)."""
    if not traces:
        return np.zeros((target_height, target_height), dtype=np.uint8)

    all_pts = np.vstack(traces)
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    w_raw = max(float(max_xy[0] - min_xy[0]), 1.0)
    h_raw = max(float(max_xy[1] - min_xy[1]), 1.0)

    scale = (target_height - 2 * padding) / h_raw
    # Clamp extreme aspect ratios so giant horizontal dashes stay reasonable
    if w_raw * scale > 1400:
        scale = 1400.0 / w_raw

    canvas_w = max(int(np.ceil(w_raw * scale)) + 2 * padding, 32)
    canvas_h = max(int(np.ceil(h_raw * scale)) + 2 * padding, 32)

    # Render at 2x supersampled resolution for crisp fractional stroke thickness
    ss = 2
    canvas = np.zeros((canvas_h * ss, canvas_w * ss), dtype=np.uint8)
    stroke_px = max(1, int(round(thickness * ss)))

    for t in traces:
        pts = (t - min_xy) * scale + padding
        pts_int = np.round(pts * ss).astype(np.int32)
        if len(pts_int) == 1 or np.all(pts_int == pts_int[0]):
            cx, cy = int(pts_int[0, 0]), int(pts_int[0, 1])
            cv2.circle(canvas, (cx, cy), max(1, stroke_px // 2), 255, -1, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(
                canvas,
                [pts_int.reshape(-1, 1, 2)],
                isClosed=False,
                color=255,
                thickness=stroke_px,
                lineType=cv2.LINE_AA,
            )

    return cv2.resize(canvas, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)