import erode
import dilate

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
