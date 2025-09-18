README.txt
Hafiz Abdullah Muhammad
BSAI23034
Assignment-01
													Motion Detection using Classical CV

This project implements a **motion detection pipeline** using classical computer vision techniques.  
It loads frames from an input folder, computes a background model (mean + variance), detects moving objects, performs morphological cleaning, applies connected-component analysis (CCA), and saves the resulting binary masks as images and as a video file.  

---

Installation

You need Python 3 and the following libraries:  
```bash
pip install numpy pillow matplotlib imageio
```

---

How to Run

Run the code using:  
```bash
python3 changeDetection.py     --input_folder "path/to/input_folder"     --output_folder "path/to/output_folder"     --input_ext "png"     --output_ext "png"     --video_format "mp4"
```

'''
I have uploaded .py file for every function seprately and a "changeDetection.py" file seprately to run on bash either download all files and run main.py or just download changeDetection.py and run this file directly.
'''

Parameters:
- `--input_folder` → Folder containing input frames.  
- `--output_folder` → Folder where output masks and video will be saved.  
- `--input_ext` → Extension of input frames (png, jpg, jpeg).  
- `--output_ext` → Extension of saved masks (png, jpg).  
- `--video_format` → Video format for output (mp4, avi).  

---

Example

Suppose you have frames in `./sample_frames/` and want to save results in `./output/`:  

```bash
python3 changeDetection.py     --input_folder "./sample_frames"     --output_folder "./output"     --input_ext "png"     --output_ext "png"     --video_format "mp4"
```

Expected Output
- Binary masks saved in `./output/` as:  
  ```
  mask_0000.png
  mask_0001.png
  mask_0002.png
  ...
  ```
- Video saved as:  
  ```
  ./output/output_video.mp4
  ```
- Console messages like:  
  ```
  [INFO] Saved 120 masks to './output/' as PNGs.
  [INFO] Video saved at './output/output_video.mp4'
  ```

---

Other Examples

Uncomment one of the following and change paths as needed:

```bash
# Example with JPG input frames and AVI output video
# python3 changeDetection.py --input_folder "./my_jpg_frames" --output_folder "./output_jpg" --input_ext "jpg" --output_ext "png" --video_format "avi"

# Example with custom output mask format
# python3 changeDetection.py --input_folder "./frames_set2" --output_folder "./output_set2" --input_ext "jpeg" --output_ext "jpg" --video_format "mp4"
```
