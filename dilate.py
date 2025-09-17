import numpy as np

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

"""
As the above dilate code has 5 nested loops.
its time complexity is very high so following is code whose time complexity is adjusted.
"""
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
