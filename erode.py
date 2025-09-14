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
    
    return result.astype(np.uint8)