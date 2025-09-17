import numpy as np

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
