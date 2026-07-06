# Watershed Segmentation & Evaluation Pipeline

This folder contains the conventional image segmentation implementation using the **marker-based Watershed** algorithm on the Oil Spill Dataset. It includes a complete evaluation pipeline computing various spatial and boundary-based metrics.

---

## Folder Structure

- `watershed.py`: Core module implementing the Watershed segmentation algorithm, marker generators (`unsupervised` and `gt_guided`), and metric computations.
- `evaluate.py`: The evaluation script that runs the Watershed algorithm on the validation split and reports the aggregate performance metrics.
- `visuals/`: Directory containing visual plots of the input image, segmented output, and annotated ground truth mask.
- `README.md`: This documentation file.

---

## How to Run the Pipeline

First, ensure your virtual environment is active.

### Run the Evaluation Script
Evaluate the Watershed algorithm on the validation set. The script reads the validation images and their corresponding binary masks directly from the dataset. The script has several configurable flags:

```bash
# Run evaluation on the first 100 validation images with unsupervised markers and smoothing
python evaluate.py --strategy unsupervised --smooth True --num-images 100 --save-plots 5

# Run evaluation on the entire validation dataset (1,615 images)
python evaluate.py --num-images all --save-plots 5

# Run evaluation with ground-truth-guided markers to find the upper bound performance
python evaluate.py --strategy gt_guided --num-images 100
```

**Arguments:**
- `--strategy`: Choose between:
  - `unsupervised` (default): Markers are generated automatically using Otsu's thresholding, morphological dilation (for sure background), and distance transform thresholding (for sure foreground).
  - `gt_guided`: Markers are derived from the ground truth mask (eroding for sure foreground, dilating for sure background).
- `--smooth`: Apply a 5x5 Gaussian smoothing filter before watershed (`True`/`False`, default: `True`).
- `--num-images`: Number of images to run (`all` or an integer, default: `all`).
- `--save-plots`: Number of validation plots to save in `visuals/` (default: `5`).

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

Based on our evaluation tests on the full validation split (1,615 images), we observed the following insights:

### 1. Comparison of Watershed vs. Region Growing (on all 1,615 images)
* **Region Growing (Thresh=30)**: F1 = **0.4345**, IoU = **0.3354**, Recall = **0.4688**, ASSD = **61.79 px**
* **Watershed (Unsupervised)**: F1 = **0.6195**, IoU = **0.5017**, Recall = **0.7790**, ASSD = **39.42 px**
* *Insight*: Watershed yields a massive boost in Recall (from 46.88% to 77.90%) and reduces boundary distance error by over 36%. Region growing is easily trapped by local speckle noise because it expands using a rigid pixel-by-pixel threshold. Watershed floods regions from markers and stops at high-gradient boundary ridges, capturing the complete oil spill body much more robustly.

### 2. Guided vs. Unsupervised Markers (on all 1,615 images)
* **Unsupervised**: F1 = **0.6195**, IoU = **0.5017**, Recall = **0.7790**, ASSD = **39.42 px**
* **GT-Guided (Supervised Upper Bound)**: F1 = **0.8678**, IoU = **0.8028**, Recall = **0.8934**, ASSD = **2.10 px**
* *Insight*: When guided by ground truth markers, the watershed boundary converges almost perfectly to the true oil spill (ASSD of only 2.10 pixels, F1 of 0.8678). While this represents a semi-supervised upper bound, the unsupervised version (F1 = 0.6195) represents a very strong conventional baseline for automatic segmentation.
