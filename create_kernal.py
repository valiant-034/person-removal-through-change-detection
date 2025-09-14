import numpy as np

def create_kernel(kernel_size=3):
    if kernel_size <= 0:
        raise ValueError("Kernel size must be positive")
    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return kernel