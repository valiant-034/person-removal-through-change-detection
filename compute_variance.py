import numpy as np

def compute_variance(frames: np.ndarray, mean_frame: np.ndarray) -> np.ndarray:
    F, H, W = frames.shape
    variance = np.zeros((H, W), dtype=float)

    for h in range(H):
        for w in range(W):
            sum_sq_diff = 0.0  # use float to avoid overflow
            for f in range(F):
                diff = float(frames[f, h, w]) - float(mean_frame[h, w])
                sum_sq_diff += diff * diff
            variance[h, w] = sum_sq_diff / F

    return variance.astype(np.float32)  # keep as float for variance representation

