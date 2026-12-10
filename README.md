# CEAM Week 2 – Lane Line Extractor

A classical computer vision project using OpenCV, NumPy and Matplotlib to extract white and yellow lane markings from static road images.

## Processing Pipeline

1. **Gaussian Blur** – Reduces noise in the original image.
2. **HSV Conversion** – Converts the image to HSV for colour-based filtering.
3. **Colour Masking** – Isolates white and yellow pixels and combines them into a single mask.
4. **Gaussian Blur** – Smooths the combined mask before edge detection.
5. **Canny Edge Detection** – Extracts the boundaries of the detected lane markings.
6. **Region of Interest (ROI)** – Uses a proportional trapezoidal mask to isolate the road area and remove unwanted surroundings.

## Test Images and Results

- Sample road images are provided in the `Images` folder.
- Processing results and visualisations are provided in the `screenshots` folder.

## Limitations

- Fixed HSV thresholds may not work well under varying lighting conditions and shadows.
- The ROI may require adjustment depending on the camera angle and road layout.
- Faded or distant lane markings may not be detected accurately.
- Other white and yellow objects within the ROI may also be detected.

The project relies entirely on classical computer vision techniques without using machine learning.

Usage of AI - to understand how each libraries work and to write the readme.

