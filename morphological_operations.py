import erode
import dilate
import numpy as np

def morphological_operations(mask , kernel_size):
    eroded = erode.erode(mask, kernel, (1,1), iterations=1)
    cleaned = dilate.dilate(eroded, kernel, (1,1), iterations=1)
    return cleaned
"""
dilate and erode has two functions fast version has low cost of time.
So for them morphological_operation_fast is implemented.
"""
def morphological_operation_fast(mask, kernel, anchor = (1,1), e_iterations = 1, d_iterations = 1):
    eroded_mask = erode.erode_fast(mask, kernel, anchor, e_iterations)
    cleaned_x = dilate.dilate_fast(eroded_mask, kernel, anchor, d_iterations)
    return cleaned_x

def morphological_operation_on_all_masks(masks, kernel, anchor = (1,1) , e_iterations = 1 , d_iterations = 1):
    cleaned_masks = np.zeros_like(masks)
    for i in range(masks.shape[0]):
        cleaned_masks[i] = morphological_operation_fast(masks[i], kernel, anchor, e_iterations, d_iterations)
    return cleaned_masks

