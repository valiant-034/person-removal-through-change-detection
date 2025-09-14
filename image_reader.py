import numpy as np
import os
from PIL import Image

def read_frames(path: str) -> np.ndarray:
    # List all image files in folder and sort to keep frame order
    image_files = sorted(
        [f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    )

    frames = []
    for img_file in image_files:
        img_path = os.path.join(path, img_file)

        # Open image using PIL
        img = Image.open(img_path)
        img = img.convert("RGB")  # Ensure it's RGB

        # Convert to numpy array
        img_array = np.array(img)

        # Manual grayscale conversion: Y = 0.299R + 0.587G + 0.114B
        R = img_array[:, :, 0]
        G = img_array[:, :, 1]
        B = img_array[:, :, 2]

        gray = (0.299 * R + 0.587 * G + 0.114 * B).astype(np.uint8)

        frames.append(gray)
    # Stack all frames into a single ndarray
    return np.stack(frames, axis=0)

# Example usage:
# frames = read_frames("pic0")
# print(frames.shape)   # -> [F, H, W]