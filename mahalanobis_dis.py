"""For each new frame Compute Mahalanobis Distance
To decide if a pixel belongs to the background or moving object, compute:
mahalanobis distance: M = sqrt((I - mean)^2 / variance)
If M > threshold we will classify it as a change/foreground pixel. threshold = 5.0"""
import numpy as np

def compute_mask(frame, mean_frame, variance_frame, threshold=5.0):
    # Small value to prevent division by zero in variance.
    epsilon = 1e-6
    safe_variance = variance_frame + epsilon
    # Calculate squared difference from the mean.
    squared_diff = (frame - mean_frame) ** 2
    mahalanobis_squared = squared_diff / safe_variance
    # Calculate the Mahalanobis distance.
    mahalanobis_distance = np.sqrt(mahalanobis_squared)
    # binary mask based on the threshold.
    mask = (mahalanobis_distance > threshold)
    return mask

def compute_masks_for_frames(frames, mean_frame, variance_frame, threshold=5.0):
    """
    Applies the compute_mask function to a batch of frames.
    This function iterates through a stack of frames and computes a binary mask
    for each using the provided mean and variance frames. The resulting masks
    are stacked together and returned.
    """
    masks = np.zeros(frames.shape)
    for i in range(frames.shape[0]):
        masks[i] = compute_mask(frames[i].astype(float), mean_frame.astype(float), variance_frame.astype(float), threshold)
    return masks
