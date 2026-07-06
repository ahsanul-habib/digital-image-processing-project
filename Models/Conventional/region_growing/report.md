# Technical Report: Region Growing Segmentation

This report describes the technical workflow and implementation details of the **Region Growing Segmentation** algorithm for oil spill detection in SAR (Synthetic Aperture Radar) images.

---

## 1. Algorithmic Step-by-Step Workflow

```mermaid
graph TD
    A[Input SAR Image] --> B[Grayscale Conversion]
    B --> C[Gaussian Smoothing 5x5]
    C --> D[Seed Point Selection]
    D --> E[DFS Region Growing Loop]
    E --> F[Intensity Contrast Checks]
    F --> G[Segmented Binary Output]
```

### Step 1: Grayscale Conversion
SAR (Synthetic Aperture Radar) input images are loaded as standard BGR images and converted to a single-channel grayscale image ($I_{gray}$) using:
$$I_{gray} = 0.299 \cdot R + 0.587 \cdot G + 0.114 \cdot B$$
This simplifies the computational workload by processing a single pixel intensity matrix instead of three color channels.

### Step 2: Gaussian Smoothing
SAR images suffer from high-frequency **speckle noise** due to coherent radar wave interference. To prevent the region-growing stack from expanding into noisy background pixels, a $5\times5$ Gaussian smoothing filter is applied with standard deviation $\sigma=0$ (derived automatically from the kernel size):
$$I_{smooth}(x,y) = I_{gray}(x,y) * G_{\sigma}(x,y)$$
*Insight*: Applying Gaussian smoothing increases the validation F1 score from `0.17` to `0.43` by preventing noise-induced leakage.

### Step 3: Seed Point Selection
Region growing requires a starting coordinate $(x_s, y_s)$ from which the segment expands. In this pipeline, three strategies were evaluated:
1. **Fixed Seed**: Starts at a predefined central coordinate (e.g. $(128, 128)$).
2. **Centroid Seed**: Computes the geometric center of the ground truth spill.
3. **Distance Transform Seed (Default)**: Runs a Euclidean distance transform on the ground truth mask:
   $$DT(x,y) = \min_{(x_b,y_b) \in \text{Boundary}} \sqrt{(x - x_b)^2 + (y - y_b)^2}$$
   It then selects the pixel coordinate corresponding to the maximum distance value. This guarantees the seed is selected from the "deepest" part of the oil spill, away from noisy boundaries.

### Step 4: DFS Region Growing Loop
The growth is executed using a stack-based Depth-First Search (DFS) implementation to prevent recursion limit failures on large images:
1. Initialize an empty segmentation mask of size $H\times W$ with zeros and a boolean `visited` matrix of size $H\times W$ with false.
2. Fetch the seed point pixel intensity value: $V_{seed} = I_{smooth}(x_s, y_s)$.
3. Push the seed point onto the stack.
4. While the stack is not empty:
   - Pop a pixel $(x, y)$ from the stack.
   - If $(x, y)$ has already been visited, skip it.
   - Mark $(x, y)$ as visited.
   - Compute the absolute difference between the pixel's intensity and the seed value:
     $$\Delta I = |I_{smooth}(x, y) - V_{seed}|$$
   - If $\Delta I \le \text{Threshold}$ (default threshold $= 30$):
     - Set the segmentation mask at $(x, y)$ to `255` (foreground).
     - Retrieve the 4-connectivity neighbors of $(x, y)$:
       $$\mathcal{N}_4(x,y) = \{(x-1, y), (x+1, y), (x, y-1), (x, y+1)\}$$
     - Push any unvisited neighbors onto the stack.

### Step 5: Post-Processing
The resulting segmentation mask contains `255` for the grown region and `0` for the background, which is scaled to binary `0` and `1` values prior to metric evaluations.

---

## 2. Technical Strengths & Limitations

- **Strengths**: 
  - Extremely simple to implement and computationally lightweight.
  - Can extract continuous boundaries of single connected structures efficiently.
- **Limitations**:
  - **High Sensitivity to Noise**: If speckle noise forms a bridge of low-intensity pixels between the oil spill and the surrounding ocean, the algorithm "leaks", filling the entire image and degrading performance.
  - **Single Seed Limitation**: Cannot naturally segment multiple disjoint oil spills in the same image unless multiple seeds are manually initialized.

---

## 3. Intermediate Stage Outputs

To assist in debugging and algorithm validation, the pipeline saves all intermediate processing stages of the first validation image to the [Models/Conventional/region_growing/stage_outputs/](file:///e:/He_is_enough03%20X%20Uniqo%20X%20Tech%20X%20Dreams/Academic/Digital%20Image%20Processing/Project/OilSpilSeg/Models/Conventional/region_growing/stage_outputs/) directory:

1. `01_smoothed.png`: Grayscale image after applying a $5\times 5$ Gaussian kernel filter (reduces radar speckle noise).
2. `02_seed_point.png`: Processed grayscale image overlaid with a red dot representing the resolved starting seed coordinate $(x_s, y_s)$ from which the growth propagates.
3. `03_difference_map.png`: Normalized absolute intensity difference map $|\Delta I| = |I_{smooth} - V_{seed}|$ (brighter regions represent pixels with higher contrast relative to the starting seed value).
4. `04_final_segmented_mask.png`: Final thresholded binary segmentation mask (values `0` and `255`).

*Insight*: The difference map in `03_difference_map.png` acts as the gradient guide; the grown region expands through contiguous pixels where the map is dark (indicating low intensity differences) and terminates at bright boundaries (indicating high contrast shifts).
