import create_kernal as ck
import erode
import dilate

def morphological_operations(mask , kernel_size = 3):
    kernel = ck.create_kernel(kernel_size)
    eroded = erode.erode(mask, kernel, (1,1), iterations=1)
    cleaned = dilate.dilate(eroded, kernel, (1,1), iterations=1)
    return cleaned