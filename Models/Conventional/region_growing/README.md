# Region Growing Segmentation & Evaluation Pipeline

This folder contains the conventional image segmentation implementation using the **Region Growing** algorithm on the Oil Spill Dataset. It includes a complete evaluation pipeline computing various spatial and boundary-based metrics directly on the dataset's masks.

---

## Folder Structure

- `region_growing.py`: Core module implementing the region growing algorithm, seed selection strategies, and mathematical metric computations.
- `evaluate.py`: The evaluation script that runs region growing on the validation set and reports the aggregate performance metrics.
- `visuals/`: Directory containing visual plots of the input image, segmented output, and annotated ground truth mask.
- `README.md`: This documentation file.

---

## How to Run the Pipeline

First, ensure your virtual environment is active.

### Run the Evaluation Script
Evaluate the algorithm on the validation set. The script reads the validation images and their corresponding binary masks, then computes the metrics. The script has several configurable flags:

```bash
# Run evaluation on the first 100 validation images with dynamic seeds and smoothing
python evaluate.py --seed-strategy distance_transform --smooth True --threshold 30 --num-images 100 --save-plots 5

# Run evaluation on the entire validation dataset (1,615 images)
python evaluate.py --num-images all --save-plots 5
```

**Arguments:**
- `--seed-strategy`: Choose between:
  - `distance_transform` (recommended): Dynamic seed placed at the point inside the ground truth mask that is furthest from the boundaries (using distance transform).
  - `centroid`: Dynamic seed placed at the closest mask pixel to the ground truth centroid.
  - `fixed`: Uses a fixed seed point `(128, 128)`.
- `--threshold`: Intensity difference threshold for region growing (default: `10`).
- `--smooth`: Apply a 5x5 Gaussian smoothing filter before growing (`True`/`False`, default: `True`).
- `--num-images`: Number of images to run (`all` or an integer, default: `all`).
- `--save-plots`: Number of visualization plots to save in `visuals/` (default: `5`).

---

## Metrics Explained

The pipeline evaluates predictions using eight key segmentation metrics:

1. **F1 Score (Dice Coefficient)**: Measures the spatial overlap between ground truth $Y$ and prediction $\hat{Y}$:
   $$F1 = \frac{2 \times |Y \cap \hat{Y}|}{|Y| + |\hat{Y}|}$$
2. **IoU (Intersection over Union)**: Standard Jaccard Index for the foreground (oil spill) class:
   $$IoU_{\text{fg}} = \frac{|Y \cap \hat{Y}|}{|Y \cup \hat{Y}|}$$
3. **Background IoU**: Jaccard Index computed for the background (water) class.
4. **Mean IoU (mIoU)**: The average of the Foreground IoU and Background IoU.
5. **Precision**: The fraction of predicted pixels that are correct:
   $$\text{Precision} = \frac{|Y \cap \hat{Y}|}{|\hat{Y}|}$$
6. **Recall**: The fraction of ground truth pixels that are successfully segmented:
   $$\text{Recall} = \frac{|Y \cap \hat{Y}|}{|Y|}$$
7. **Pixel Accuracy**: The percentage of correctly classified pixels across the entire image:
   $$\text{Pixel Accuracy} = \frac{TP + TN}{\text{Total Pixels}}$$
8. **Boundary IoU**: Evaluates boundary alignment by calculating the overlap of the boundaries of the ground truth and prediction within a distance $d$ (using morphological erosion):
   $$\text{Boundary IoU} = \frac{|(G_d \cap G) \cap (P_d \cap P)|}{|(G_d \cap G) \cup (P_d \cap P)|}$$
9. **Average Surface Distance (ASSD)**: Computes the average symmetric Euclidean distance from the boundary of the ground truth to the boundary of the prediction, and vice versa. It is calculated efficiently using Euclidean Distance Transforms:
   $$ASSD = \frac{1}{|A| + |B|} \left( \sum_{a \in A} d(a, B) + \sum_{b \in B} d(b, A) \right)$$

---

## Findings & Discussion

Based on our evaluation tests on the validation subset, we observed the following insights:

### 1. The Impact of Speckle Noise & Smoothing (at Threshold = 30)
* **With Smoothing (Gaussian 5x5)**: F1 = **0.3488**, IoU = **0.2489**, Recall = **0.2977**, ASSD = **74.44 pixels**
* **Without Smoothing (Raw Images)**: F1 = **0.1796**, IoU = **0.1187**, Recall = **0.1371**, ASSD = **96.68 pixels**
* *Insight*: SAR images contain severe speckle noise that traps the region growing algorithm immediately. Applying a smoothing filter is essential for the region to expand and capture the actual structure of the oil spill.

### 2. Seed Point Strategy (at Threshold = 30)
* **Dynamic Seed (Distance Transform Peak)**: F1 = **0.3488**, Background IoU = **0.7928**, Pixel Accuracy = **0.8038**
* **Fixed Seed (128, 128)**: F1 = **0.1467**, Background IoU = **0.4686**, Pixel Accuracy = **0.4873**
* *Insight*: Using a fixed seed point is problematic because oil spills are located dynamically across images. If the fixed seed falls on the background, the algorithm segments the sea rather than the spill, causing massive false positives and a drop in background IoU and pixel accuracy.

### 3. Intensity Threshold Tuning (with Smoothing and Dynamic Seeds)
* **Threshold = 10**: F1 = **0.0871**, Recall = **0.0534**, Precision = **0.9334**, ASSD = **114.55 pixels**
* **Threshold = 20**: F1 = **0.2467**, Recall = **0.1805**, Precision = **0.8604**, ASSD = **88.05 pixels**
* **Threshold = 30**: F1 = **0.3488**, Recall = **0.2977**, Precision = **0.8025**, ASSD = **74.44 pixels**
* **Threshold = 40**: F1 = **0.4006**, Recall = **0.3968**, Precision = **0.7312**, ASSD = **66.88 pixels**
* **Threshold = 50**: F1 = **0.4362**, Recall = **0.5184**, Precision = **0.6467**, ASSD = **58.88 pixels**
* *Insight*: As the threshold increases, the recall increases because the region grows more freely. Although precision drops slightly, the overall spatial overlap (F1 score) and average surface distance improve significantly.
