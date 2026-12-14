import cv2
import numpy as np


def simulate_camera_photo(
    ink_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Composite a clean ink mask (0..255) onto synthetic ruled/plain paper
    with uneven lighting shadows, blur, and sensor noise.
    Returns a uint8 grayscale photo (dark ink on light paper).
    """
    h, w = ink_mask.shape

    # 1. Off-white paper base
    base_val = rng.uniform(210, 245)
    paper = np.full((h, w), base_val, dtype=np.float32)

    # Subtle paper grain
    paper += rng.normal(0.0, 3.0, size=(h, w)).astype(np.float32)

    # 2. Optional faint notebook ruled lines
    if rng.random() < 0.65:
        spacing = int(rng.integers(28, 48))
        offset = int(rng.integers(0, spacing))
        line_darkness = rng.uniform(12, 32)
        for y in range(offset, h, spacing):
            cv2.line(paper, (0, y), (w - 1, y), float(base_val - line_darkness), thickness=1)

    # 3. Uneven illumination gradient + shadow blob
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(w - 1, 1)
    ny = yy / max(h - 1, 1)

    gx = rng.uniform(-0.25, 0.25)
    gy = rng.uniform(-0.25, 0.25)
    illum = 1.0 + gx * (nx - 0.5) + gy * (ny - 0.5)

    # Smooth shadow blob
    if rng.random() < 0.8:
        cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
        sigma = rng.uniform(0.25, 0.6)
        strength = rng.uniform(0.15, 0.40)
        blob = np.exp(-(((nx - cx) ** 2 + (ny - cy) ** 2) / (2 * sigma ** 2)))
        illum *= (1.0 - strength * blob)

    illum = np.clip(illum, 0.45, 1.15)

    # 4. Composite ink onto paper before lighting
    alpha = (ink_mask.astype(np.float32) / 255.0)
    ink_val = rng.uniform(15, 70)  # Dark pen/pencil ink
    scene = paper * (1.0 - alpha) + ink_val * alpha
    scene *= illum

    # 5. Mild camera defocus blur
    if rng.random() < 0.75:
        sigma_blur = float(rng.uniform(0.3, 0.85))
        scene = cv2.GaussianBlur(scene, (3, 3), sigmaX=sigma_blur)

    # 6. Sensor noise + rare salt-and-pepper specks
    scene += rng.normal(0.0, rng.uniform(2.0, 6.0), size=(h, w)).astype(np.float32)
    if rng.random() < 0.5:
        speck_prob = rng.uniform(0.0005, 0.002)
        rand_map = rng.random((h, w))
        scene[rand_map < speck_prob] = 250.0
        scene[(rand_map >= speck_prob) & (rand_map < 2 * speck_prob)] = 20.0

    return np.clip(scene, 0, 255).astype(np.uint8)