import cv2
import numpy as np

TARGET_H = 160
TARGET_W = 640


def preprocess_image(
    image: np.ndarray,
    return_uint8: bool = False,
) -> np.ndarray:
    """
    Deterministic preprocessing pipeline:
      1. Grayscale uint8 conversion
      2. Gaussian Adaptive Thresholding (blockSize=25, C=10) + mild opening
      3. Tight ink bounding-box crop + 10px padding
      4. Aspect-ratio preserving resize & symmetric zero-pad to (1, 160, 640)
      5. Normalize to [-1.0, 1.0] float32 (or uint8 [0, 255] if return_uint8=True)
    """
    if image.ndim == 3:
        if image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    height, width = gray.shape[:2]
    if height > 320 or width > 960:
        scale = min(240.0 / height, 960.0 / width)
        gray = cv2.resize(
            gray,
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )

    # White ink (255) on black background (0)
    thresh = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=10,
    )

    # Mild morphological opening removes isolated 1px speckles while preserving dots/bars
    kernel = np.ones((2, 2), dtype=np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    coords = cv2.findNonZero(cleaned)
    if coords is None:
        canvas = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    else:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = cleaned[y : y + h, x : x + w]
        padded = cv2.copyMakeBorder(
            cropped, 10, 10, 10, 10, borderType=cv2.BORDER_CONSTANT, value=0
        )

        ph, pw = padded.shape
        scale = min(TARGET_H / ph, TARGET_W / pw)
        new_w = max(1, int(round(pw * scale)))
        new_h = max(1, int(round(ph * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(padded, (new_w, new_h), interpolation=interp)

        canvas = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        top = (TARGET_H - new_h) // 2
        left = (TARGET_W - new_w) // 2
        canvas[top : top + new_h, left : left + new_w] = resized

    if return_uint8:
        return canvas

    tensor = (canvas.astype(np.float32) / 127.5) - 1.0
    return tensor[np.newaxis, :, :]  # (1, 160, 640)