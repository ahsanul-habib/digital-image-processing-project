# Canny Morphological Segmentation Pipeline

This folder contains the implementation of the **Canny Edge Detection + Morphological Closing + Contour Filling** segmentation pipeline.

---

## Technical Workflow Steps

1. **Noise Reduction (Gaussian Blur)**: The grayscale input image is smoothed using a Gaussian filter to eliminate high-frequency radar speckle noise before computing gradients.
2. **Inversion**: Inverts the image ($255 - I$) to keep the pipeline consistent with other models.
3. **Canny Edge Detection**: Runs standard Canny edge hysteresis detection using a low and high threshold.
4. **Morphological Closing**: Applies a morphological closing operation (dilation followed by erosion using a rectangular structuring element) to seal gaps in Canny contour boundaries.
5. **Contour Detection**: Traces continuous outlines using `cv2.findContours` on the closed edge maps.
6. **Contour Area Filtering**: Filters out contours that are too small (noise) or too large (image boundary frames).
7. **Region Filling**: Fills the interior of the selected contours with solid white (`255`) to construct the final binary segmentation mask.

---

## How to Run

### 1. Batch Validation Evaluation
Evaluate the pipeline on the validation split:

```bash
# Evaluate on all 1,615 validation images (Default parameters)
python evaluate.py --num-images all --save-plots 5

# Customize Canny thresholds and morphological parameters
python evaluate.py --canny-min 30 --canny-max 100 --close-kernel 5 --close-iters 2 --num-images 200
```

**Arguments:**
- `--smooth`: Apply Gaussian smoothing filter (`True`/`False`, default: `True`).
- `--blur-kernel`: Gaussian blur kernel size (default: `5`).
- `--canny-min`: Canny minimum threshold (default: `30`).
- `--canny-max`: Canny maximum threshold (default: `100`).
- `--close-kernel`: Morphological closing kernel size (default: `5`).
- `--close-iters`: Morphological closing iterations (default: `2`).
- `--min-area`: Minimum contour area in pixels to keep (default: `20`).
- `--num-images`: Number of images to run (`all` or integer, default: `all`).
- `--save-plots`: Number of visuals to save (default: `5`).

### 2. Single Image Segmentation (test.py)
Segment any arbitrary image:

```bash
python test.py --image "path/to/your/image.png" --output "xyz.png"
```
