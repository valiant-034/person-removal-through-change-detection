# For each new frame Compute Mahalanobis Distance
# To decide if a pixel belongs to the background or moving object, compute:
# mahalanobis distance: M = sqrt((I - mean)^2 / variance)
# If M > threshold we will classify it as a change/foreground pixel. threshold = 5.0
import numpy as np

def compute_mask(frame, mean_frame, variance_frame, threshold=5.0):
    epsilon = 1e-6
    safe_variance = variance_frame + epsilon

    squared_diff = (frame - mean_frame) ** 2
    mahalanobis_squared = squared_diff / safe_variance
    mahalanobis_distance = np.sqrt(mahalanobis_squared)

    mask = (mahalanobis_distance > threshold).astype(np.uint8)
    return mask

def compute_masks_for_frames(frames, mean_frame, variance_frame, threshold=5.0):
    masks = np.zeros(frames.shape, dtype=np.uint8)
    for i in range(frames.shape[0]):
        masks[i] = compute_mask(frames[i].astype(float), mean_frame.astype(float), variance_frame.astype(float), threshold)
    return masks