import numpy as np

def compute_mean(frames: np.ndarray) -> np.ndarray:
    F, H, W = frames.shape
    mean = np.zeros((H, W), dtype=float)

    for h in range(H):
        for w in range(W):
            sum_val = 0.0  # use float to avoid overflow
            for f in range(F):
                sum_val += float(frames[f, h, w]) 
            mean[h, w] = sum_val / F

    return mean.astype(np.uint8) # convert back to uint8 for image representation

