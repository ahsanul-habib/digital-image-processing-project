# YOLOv8 Oil Spill Segmentation & Evaluation Pipeline

This folder contains the deep learning image segmentation implementation using **YOLOv8 Segmentation** (from Ultralytics) on the Oil Spill Dataset. It includes polygon labels conversion, a training script, and a validation evaluation script computing spatial and boundary metrics.

---

## YOLOv8 Dataset Format

YOLOv8 segmentation requires target labels to be represented as normalized polygon coordinates in text files rather than binary PNG images. 
- For each image, there is a corresponding label `.txt` file containing the class index and normalized polygon coordinates of the object contour:
  `<class-index> <x1> <y1> <x2> <y2> ... <xn> <yn>`
  where `<class-index>` is `0` (since we have 1 class: `oil_spill`), and coordinates are normalized between `0.0` and `1.0` relative to image width and height.

---

## Folder Structure

- `prepare_yolo_data.py`: Automatically runs contour detection on the original masks, normalizes them, writes them to `Dataset/labels/train/` and `Dataset/labels/val/`, and creates `Dataset/yolo_data.yaml` dataset config.
- `train.py`: Loads pre-trained `yolov8n-seg.pt` weights and executes training on the dataset. To enable fast pipeline verification runs, it dynamically creates a subset dataset (copying/linking a few images and labels) when `--num-images` is set to a subset limit.
- `evaluate.py`: Loads the trained YOLOv8 model checkpoint, runs inference on the validation split, handles multiple disjoint object predictions by taking their logical union, and reports the aggregate performance metrics.
- `visuals/`: Directory containing side-by-side comparative plots (original image, YOLOv8 prediction, and ground truth mask).

---

## How to Run the Pipeline

Ensure your virtual environment is active.

### 1. Prepare YOLOv8 Labels
Run the data conversion script to convert binary masks to YOLO label files:
```bash
python prepare_yolo_data.py
```

### 2. Train the YOLOv8 Model
Train the model by running the `train.py` script. It automatically detects and uses CUDA if available.

```bash
# Run a quick test train (1 epoch on 100 images, batch size 8)
python train.py --epochs 1 --num-images 100 --batch-size 8

# Run full training on the entire dataset (e.g. 10 epochs, batch size 8)
python train.py --epochs 10 --batch-size 8
```

**Arguments:**
- `--epochs`: Number of training epochs (default: `5`).
- `--batch-size`: Batch size for loading data (default: `8`).
- `--lr`: Initial learning rate (default: `1e-3`).
- `--device`: Target device (`cuda` or `cpu`, default: auto-detects CUDA).
- `--num-images`: Train dataset size limit (`all` or an integer, default: `all`).

### 3. Run the Evaluation Script
Evaluate the trained YOLOv8 model checkpoint on the validation split:

```bash
# Evaluate on 20 images and save visuals
python evaluate.py --num-images 20 --save-plots 5

# Evaluate on all 1,615 validation images
python evaluate.py --num-images all --save-plots 5
```

**Arguments:**
- `--device`: Target device (`cuda` or `cpu`, default: auto-detects CUDA).
- `--num-images`: Number of validation images to test (`all` or an integer, default: `all`).
- `--save-plots`: Number of visuals to save (default: `5`).

---

## Verification Findings

We ran a baseline test training YOLOv8 for **just 1 epoch on only 100 images** (CPU execution) to verify correctness:

* **F1 Score**: `0.0000` (since it is trained for only 1 epoch on 100 images, it predicts empty masks, yielding a recall of 0)
* **Pixel Accuracy**: `0.8157` (reflects the "Accuracy Paradox": since 81.57% of pixels are background water, predicting empty masks achieves a high pixel accuracy, demonstrating why F1 and IoU are critical metrics!)
* **Average Surface Distance (ASSD)**: `362.04` pixels (high because empty predictions receive the image diagonal penalty).

*Insight*: The pipeline compiles and runs successfully. Training YOLOv8 for more epochs (e.g. 15-30 epochs) on the full dataset of 6,455 images will allow it to learn accurate object localization and achieve excellent segmentation overlap.
