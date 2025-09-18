"""
Name: Hafiz Abdullah Muhammad
Roll no: BSAI23034
Assignment: 01
"""
import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
import imageio
import argparse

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

def save_as_png(image, output_path):
    """
    Saves a single image (2D array) as a PNG file using PIL.
    Parameters:
        image (np.ndarray): 2D array representing the image (values 0-255).
        output_path (str): Path to save the PNG file.
    """
    img = Image.fromarray(image.astype(np.uint8), mode='L')
    img.save(output_path)
    print(f"[INFO] Image saved to '{output_path}'")
    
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
        img = Image.fromarray((mask).astype(np.uint8), mode='L')
        img.save(os.path.join(output_folder, f"mask_{i:04d}.png"))

    print(f"[INFO] Saved {len(masks)} masks to '{output_folder}' as PNGs.")

def normalized_scaled(mask):
    normalized_mask = (mask - np.min(mask)) / (np.max(mask) - np.min(mask) + 1e-8)
    scaled_mask = (normalized_mask * 255).astype(np.uint8)
    return scaled_mask

def plot_frames(frames: list, num_frames: int, save_name: str) -> None:
    total_frames = min(num_frames, len(frames))
    cols = 5 

    rows = (total_frames + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten()

    for i in range(rows * cols):
        if i < total_frames:
            axes[i].imshow(frames[i], cmap='gray')
            axes[i].set_title(f"Frame {i}", fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_name, format="pdf")
    plt.close(fig)
    print("Saved as", save_name ,".pdf")

def compute_mean(frames: np.ndarray) -> np.ndarray:
    F, H, W = frames.shape
    mean = np.zeros((H, W), dtype=np.float64)

    for h in range(H):
        for w in range(W):
            sum_val = 0.0  # use float to avoid overflow
            for f in range(F):
                sum_val += float(frames[f, h, w]) 
            mean[h, w] = sum_val / F

    return mean

def compute_variance(frames: np.ndarray, mean_frame: np.ndarray) -> np.ndarray:
    F, H, W = frames.shape
    variance = np.zeros((H, W), dtype=np.float64)
    for h in range(H):
        for w in range(W):
            sum_squared_diff = 0.0  # use float to avoid overflow
            for f in range(F):
                diff = float(frames[f, h, w]) - float(mean_frame[h, w])
                sum_squared_diff += diff * diff
            variance[h, w] = sum_squared_diff / F

    return variance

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

def create_kernel(kernel_size=3):
    if kernel_size <= 0:
        raise ValueError("Kernel size must be positive")
    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return kernel

def erode(mask, kernel, anchor, iterations=1):
    # Validate inputs    
    if not (0 <= anchor[0] < kernel.shape[0] and 0 <= anchor[1] < kernel.shape[1]):
        raise ValueError("Anchor point must be within kernel bounds")
    # Convert mask to boolean for logical operations
    result = mask.astype(bool).copy()
    H, W = mask.shape
    k_size = kernel.shape[0]
    
    for _ in range(iterations):
        eroded_result = np.zeros_like(result, dtype=bool)
        
        for r in range(H):
            for c in range(W):
                if not result[r, c]:
                    continue
                # Check if kernel fits
                fits = True
                for kr in range(k_size):
                    for kc in range(k_size):
                        if kernel[kr, kc] == 0:
                            continue
                        
                        # Calculate image coordinates
                        img_r = r + (kr - anchor[0])
                        img_c = c + (kc - anchor[1])
                        
                        # Check boundaries
                        if (0 <= img_r < H and 0 <= img_c < W):
                            if not result[img_r, img_c]:
                                fits = False
                                break
                        else:
                            fits = False
                            break
                    
                    if not fits:
                        break
                
                # If kernel fits entirely, keep the pixel
                eroded_result[r, c] = fits
        
        result = eroded_result
    
    return result

def erode_fast(mask, kernel, anchor, iterations=1):
    # Validate inputs
    if not (0 <= anchor[0] < kernel.shape[0] and 0 <= anchor[1] < kernel.shape[1]):
        raise ValueError("Anchor point must be within kernel bounds")
    
    # Convert mask to boolean and ensure it's 2D
    mask = mask.astype(bool)
    H, W = mask.shape
    kH, kW = kernel.shape
    
    # Initialize result
    result = mask.copy()
    
    for _ in range(iterations):
        # Create eroded version using a vectorized approach
        eroded = np.ones_like(result, dtype=bool)
        
        # Slide the kernel over the mask using rolling
        for i in range(kH):
            for j in range(kW):
                if kernel[i, j]:
                    # Shift the mask based on kernel position relative to anchor
                    shift_r = i - anchor[0]
                    shift_c = j - anchor[1]
                    # Roll the mask (out-of-bounds treated as zero)
                    rolled = np.roll(np.roll(result, shift_r, axis=0), shift_c, axis=1)
                    # Apply logical AND only where kernel is 1
                    eroded &= rolled
                    
        result = eroded & (  # Ensure result is within original bounds
            (np.arange(H)[:, None] >= abs(min(0, shift_r))) & 
            (np.arange(H)[:, None] < H - max(0, shift_r)) & 
            (np.arange(W)[None, :] >= abs(min(0, shift_c))) & 
            (np.arange(W)[None, :] < W - max(0, shift_c))
        )
    
    return result


def dilate(mask, kernel, anchor, iterations=1):
    # Validate inputs
    if not (0 <= anchor[0] < kernel.shape[0] and 0 <= anchor[1] < kernel.shape[1]):
        raise ValueError("Anchor point must be within kernel bounds")
    
    # Convert mask to boolean for logical operations
    result = mask.astype(bool).copy()
    H, W = mask.shape
    k_size = kernel.shape[0]
    
    for _ in range(iterations):
        dilated_result = result.copy()
        
        for r in range(H):
            for c in range(W):
                # Only process background pixels that might be dilated
                if result[r, c]:
                    continue
                # Check if kernel overlaps with any foreground pixel
                overlaps = False
                for kr in range(k_size):
                    for kc in range(k_size):
                        if kernel[kr, kc] == 0:
                            continue
                        # Calculate image coordinates of kernel element
                        img_r = r - (kr - anchor[0])  # subtraction for dilation
                        img_c = c - (kc - anchor[1])
                        
                        # Check boundaries and if it hits foreground
                        if (0 <= img_r < H and 0 <= img_c < W):
                            if result[img_r, img_c]:
                                overlaps = True
                                break
                    
                    if overlaps:
                        break
                
                # If kernel overlaps with foreground, dilate this pixel
                dilated_result[r, c] = overlaps
        
        result = dilated_result
    
    return result


def dilate_fast(mask, kernel, anchor, iterations=1):
    # Validate inputs
    if not (0 <= anchor[0] < kernel.shape[0] and 0 <= anchor[1] < kernel.shape[1]):
        raise ValueError("Anchor point must be within kernel bounds")
    
    # Convert mask to boolean and ensure it's 2D
    mask = mask.astype(bool)
    H, W = mask.shape
    kH, kW = kernel.shape
    
    # Calculate padding based on kernel size and anchor
    pad_h = kH - 1 - anchor[0]
    pad_w = kW - 1 - anchor[1]
    total_pad_h = kH - 1
    total_pad_w = kW - 1
    
    # Pad the mask with zeros
    padded_mask = np.pad(mask, ((pad_h, total_pad_h - pad_h), (pad_w, total_pad_w - pad_w)), mode='constant')
    
    # Initialize result
    result = padded_mask.copy()
    
    for _ in range(iterations):
        # Create a dilated version using a convolution-like approach
        dilated = np.zeros_like(result, dtype=bool)
        
        # Slide the kernel over the padded mask
        for i in range(kH):
            for j in range(kW):
                if kernel[i, j]:
                    # Shift the mask based on kernel position relative to anchor
                    shift_r = i - anchor[0]
                    shift_c = j - anchor[1]
                    # Use rolling window to apply kernel
                    if shift_r >= 0 and shift_c >= 0:
                        rolled = np.roll(np.roll(result, shift_r, axis=0), shift_c, axis=1)
                        dilated |= rolled
                    
        result = dilated
    
    # Crop back to original size
    result = result[pad_h:pad_h + H, pad_w:pad_w + W]
    
    return result

def morphological_operations(mask, kernel):
    eroded = erode(mask, kernel, (1,1), iterations=1)
    cleaned = dilate(eroded, kernel, (1,1), iterations=1)
    return cleaned

def morphological_operation_fast(mask, kernel, anchor = (1,1), e_iterations = 1, d_iterations = 1):
    eroded_mask = erode_fast(mask, kernel, anchor, e_iterations)
    cleaned_x = dilate_fast(eroded_mask, kernel, anchor, d_iterations)
    return cleaned_x

def morphological_operation_on_all_masks(masks, kernel, anchor = (1,1) , e_iterations = 1 , d_iterations = 1):
    cleaned_masks = np.zeros_like(masks)
    for i in range(masks.shape[0]):
        cleaned_masks[i] = morphological_operation_fast(masks[i], kernel, anchor, e_iterations, d_iterations)
    return cleaned_masks

def flood_fill(mask, visited, start_r, start_c, label, labeled_mask, neighbors):
    """Flood fill from (start_r, start_c) and return component pixels."""
    queue = [(start_r, start_c)]
    visited[start_r, start_c] = True
    pixels = []

    while queue:
        r, c = queue.pop(0)
        labeled_mask[r, c] = label
        pixels.append((r, c))

        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1]:
                if mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))

    return pixels


def find_connected_components(mask, connectivity=8):
    """  
    Finds connected components in binary mask using flood fill.
    """
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")

    H, W = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    labeled_mask = np.zeros_like(mask, dtype=np.int32)
    component_info = []
    num_components = 0

    # Neighbor directions
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        neighbors += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    for r in range(H):
        for c in range(W):
            if mask[r, c] and not visited[r, c]:
                num_components += 1
                pixels = flood_fill(mask, visited, r, c, num_components, labeled_mask, neighbors)

                rows, cols = zip(*pixels) # unpacks pixels into two separate tuples
                area = len(pixels)
                avg_intensity = np.mean([mask[p] for p in pixels])
                centroid = (np.mean(rows), np.mean(cols))
                bbox = (min(rows), min(cols), max(rows), max(cols))

                component_info.append({
                    'area': area,
                    'avg_intensity': avg_intensity,
                    'centroid': centroid,
                    'bbox': bbox
                })

    return num_components, labeled_mask, component_info

def preprocess_mask(cleaned_mask, min_area=50):
    """Run CCA on mask and remove small noisy components."""
    num_components, labeled_mask, component_info = find_connected_components(cleaned_mask)

    filtered_mask = np.zeros_like(cleaned_mask)
    for i, comp in enumerate(component_info):
        if comp['area'] >= min_area:
            filtered_mask[labeled_mask == i + 1] = 1

    return filtered_mask

def preprocess_all_masks(cleaned_masks, min_area=50):
    """Run CCA on all masks and remove small noisy components."""
    processed_masks = np.zeros(cleaned_masks.shape)
    for i in range(cleaned_masks.shape[0]):
        processed_masks[i] = preprocess_mask(cleaned_masks[i], min_area)
    return processed_masks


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

def save_masks_as_video(masks, video_path, fps=30):
    """
    Creates a video from masks and saves to the specified path.
    Parameters:
        masks (np.ndarray): Array of masks [F, H, W]
        video_path (str): Full path to output .mp4 file
        fps (int): Frames per second
    """
    # Ensure folder exists
    os.makedirs(os.path.dirname(video_path), exist_ok=True)

    imageio.mimsave(video_path, masks, fps=fps)
    print(f"[INFO] Video saved at '{video_path}'")

def main():
    parser = argparse.ArgumentParser(description="Motion Detection using Classical CV")
    parser.add_argument('--input_folder', type=str, required=True, help='Path to input folder containing frames')
    parser.add_argument('--output_folder', type=str, required=True, help='Path to save masks and video')
    parser.add_argument('--input_ext', type=str, default='png', help='Extension of input images (png, jpg, jpeg)')
    parser.add_argument('--output_ext', type=str, default='png', help='Extension of output masks (png, jpg)')
    parser.add_argument('--video_format', type=str, default='mp4', help='Video format for saving output (mp4, avi)')

    args = parser.parse_args()

    # Read frames from input folder
    frames = read_frames(args.input_folder)
    print(f"Read {len(frames)} frames from '{args.input_folder}'.")
    # Compute mean and variance
    mean_frame = compute_mean(frames[:70])
    variance_frame = compute_variance(frames[:70], mean_frame)
    print("Background model (mean and variance) computed.")
    # Compute masks
    masks = compute_masks_for_frames(frames, mean_frame, variance_frame, threshold=2.0)
    # Morphological cleaning
    kernel = create_kernel(kernel_size=3)
    cleaned_masks = morphological_operation_on_all_masks(masks, kernel, anchor=(1,1), e_iterations=1, d_iterations=3)
    print("Mask for foreground object created.")
    # Preprocess masks (CCA)
    processed_masks = preprocess_all_masks(cleaned_masks, min_area=50)
    print("Mask refined using Connected Component Analysis.")
    # Alpha blending
    uint8_mean = mean_frame.astype(np.uint8)
    blended_frames = gradual_alpha_blending(frames, np.repeat(uint8_mean[None,:,:], frames.shape[0], axis=0), processed_masks)
    print("Alpha blending completed successfully.")
    # save blended frames in png format
    save_masks_as_png(np.array(blended_frames), args.output_folder)
    print(f"Output frames written to '{args.output_folder}'.")
    # Save as video
    video_path = os.path.join(args.output_folder, f"output_video.{args.video_format}")
    save_masks_as_video(blended_frames, video_path, fps=30)
    print(f"Output video written to '{video_path}'.")

if __name__ == '__main__':
    main()

    

