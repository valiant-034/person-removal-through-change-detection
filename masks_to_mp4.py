import os
import imageio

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