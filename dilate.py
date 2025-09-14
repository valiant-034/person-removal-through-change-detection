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
    
    return result.astype(np.uint8)
