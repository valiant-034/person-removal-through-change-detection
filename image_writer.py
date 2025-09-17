import numpy as np
import os
from PIL import Image

def save_masks_as_png(masks, output_folder):
    """
    Saves binary masks as PNG images using PIL.
    Parameters:
        masks (np.ndarray): Array of masks [F, H, W] (values 0/1)
        output_folder (str): Path to output folder
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i, mask in enumerate(masks):
        img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
        img.save(os.path.join(output_folder, f"mask_{i:04d}.png"))

    print(f"[INFO] Saved {len(masks)} masks to '{output_folder}' as PNGs.")

def normalized_scaled(mask):
    normalized_mask = (mask - np.min(mask)) / (np.max(mask) - np.min(mask) + 1e-8)
    scaled_mask = (normalized_mask * 255).astype(np.uint8)
    return scaled_mask