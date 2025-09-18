import numpy as np

def gradual_alpha_blending(k, t, masks):
    """
    Gradually blend person frames (k) with background frames (t) using alpha blending.
    Parameters:
    k (list[np.ndarray]): Frames with person.
    t (list[np.ndarray]): background model frames.
    mask (np.ndarray): Binary mask of person computed in CCA.
    alpha_start (float): Starting alpha value (usually 0).
    alpha_end (float): Ending alpha value (usually 1).
    Returns:
    list[np.ndarray]: List of new frames where person fades out gradually.
    """
    k = k.astype(np.float32)
    t = t.astype(np.float32)
    masks = masks.astype(np.float32)
    n,H,W = k.shape

    blended_frames = np.zeros((n,H,W), dtype=np.float32)
    alpha_values = np.linspace(0.0, 1.0, n)
    for i in range(n):
        a = alpha_values[i]
        blended_frames[i] = k[i]*(1 - a*masks[i]) + t[i]*(a*masks[i])

    return blended_frames.astype(np.uint8)

