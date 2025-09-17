import numpy as np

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

"""
As the above erode function has 5 nested loops.
its time complexity is very high so following is code whose time complexity is adjusted.
"""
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
