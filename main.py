"""
Name: Hafiz Abdullah Muhammad
Roll no: BSAI23034
Assignment: 01
"""

import argparse
import image_reader as ir
import image_writer as iw
import image_ploter as ip
import compute_mean as cm
import compute_variance as cv
import mahalanobis_dis as md
import create_kernal as ck
import morphological_operations as mo
import Conected_Component_Analysis as cca
import Alpha_blending as ab
import masks_to_mp4 as m2v
import numpy as np
import os

def changeDetection(input_folder, output_folder,start_frame = 0,end_frame=70):
    # Read frames from the input folder
    frames = ir.read_frames(input_folder)
    print(f"Read {len(frames)} frames from '{input_folder}'.")
    # Compute background model
    mean_frame = cm.compute_mean(frames[start_frame:end_frame])
    variance_frame = cv.compute_variance(frames[start_frame:end_frame], mean_frame)
    print("Background model (mean and variance) computed.")
    # Detect person mask from the first foreground frame
    masks = md.compute_masks_for_frames(frames, mean_frame, variance_frame, threshold=2.0)
    kernal = ck.create_kernel(3)
    anchor = (1, 1)
    cleaned_mask = mo.morphological_operation_on_all_masks(masks, kernal, anchor, 1, 3)
    print("Mask for foreground object created.")

    # Apply Connected Component Analysis
    final_masks = cca.preprocess_all_masks(cleaned_mask, min_area=50)
    print("Mask refined using Connected Component Analysis.")
    # Alpha blending
    uint8_mean = mean_frame.astype(np.uint8)
    blended_frames = ab.gradual_alpha_blending(frames,np.repeat(uint8_mean[None,:,:], frames.shape[0], axis=0) , final_masks)
    print("Alpha blending completed successfully.")
    # # Write output frames
    output_video_path = os.path.join(output_folder, "output_video.mp4")
    # iw.save_as_png(mean_frame, os.path.join(output_folder, "mean_frame.png"))
    iw.save_masks_as_png(np.array(blended_frames).astype(np.uint8), output_folder)
    print(f"Output frames written to '{output_folder}'.")

    m2v.save_masks_as_video(blended_frames, output_video_path, fps=30)
    print(f"Output video written to '{output_video_path}'.")


def main():
    parser = argparse.ArgumentParser(description="Motion Detection using Classical CV")
    parser.add_argument('--input_folder', type=str, required=True, help='Path to input folder containing frames')
    parser.add_argument('--output_folder', type=str, required=True, help='Path to save masks and video')
    parser.add_argument('--input_ext', type=str, default='png', help='Extension of input images (png, jpg, jpeg)')
    parser.add_argument('--output_ext', type=str, default='png', help='Extension of output masks (png, jpg)')
    parser.add_argument('--video_format', type=str, default='mp4', help='Video format for saving output (mp4, avi)')

    args = parser.parse_args()

    changeDetection(args.input_folder, args.output_folder, args.input_ext, args.output_ext, args.video_format)


if __name__ == '__main__':
    main()

