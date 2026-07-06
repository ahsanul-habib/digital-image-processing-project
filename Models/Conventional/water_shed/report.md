# Technical Report: Marker-Based Watershed Segmentation

This report describes the technical workflow and implementation details of the **Marker-Based Watershed Segmentation** algorithm for oil spill detection in Synthetic Aperture Radar (SAR) images.

---

## 1. Marker Initialization Strategies

The watershed algorithm is marker-based, meaning the topological flooding begins from pre-defined labeled areas (markers). In this project, we implement and compare two marker initialization strategies:

### A. Unsupervised Strategy (Default Automated Mode)
In this strategy, markers are generated automatically from the input image without any external guidance:
1. **Sure Background**: Extracted by running Otsu thresholding on the inverted image followed by morphological dilation.
2. **Sure Foreground**: Extracted by applying a distance transform on the thresholded image and identifying local maxima.
3. **Unknown Region**: Defined as the transition boundary between sure foreground and sure background.

### B. Ground Truth Guided (GT-Guided) Strategy (Supervised Upper Bound)
In this strategy, markers are derived directly from the annotated ground truth mask. This simulates a scenario where seed areas are perfectly identified:
1. **Sure Foreground**: Created by applying morphological erosion on the ground truth mask (removing boundary pixels to isolate the core spill region).
2. **Sure Background**: Created by dilating the ground truth mask and inverting it (isolating areas guaranteed to be ocean water).
3. **Unknown Region**: The boundary difference where the final watershed segmentation boundary will be placed.

*Evaluation note*: The `gt_guided` strategy acts as the absolute upper performance bound for the watershed technique (yielding F1 $= 0.8678$ and ASSD $= 2.10\text{ px}$), whereas the `unsupervised` strategy represents the practical automated pipeline (yielding F1 $= 0.6195$ and ASSD $= 39.42\text{ px}$).

---

## 2. Algorithmic Step-by-Step Workflow

```mermaid
graph TD
    A[Input SAR Image] --> B[Grayscale & Smoothing]
    B --> C[Image Inversion]
    C --> D[Otsu Thresholding]
    D --> E[Morphological Opening 5x5]
    E --> F[Sure Background Dilate]
    E --> G[Distance Transform L2]
    G --> H[Sure Foreground threshold]
    F & H --> I[Define Unknown Boundary Region]
    H --> J[Connected Components Labeling]
    I & J --> K[Assemble 32-bit Marker Grid]
    K --> L[Watershed Flooding cv2.watershed]
    L --> M[Segmented Binary Output]
```

### Step 1: Grayscale & Smoothing
The input BGR SAR image is converted to single-channel grayscale. To combat SAR speckle noise, a $5\times5$ Gaussian smoothing filter is applied:
$$I_{smooth} = \text{GaussianBlur}(I_{gray}, (5, 5), 0)$$

### Step 2: Image Inversion & Otsu Thresholding
Oil spills appear as dark patches in SAR images due to the smoothing effect of oil on ocean surface waves (which reduces backscatter). Standard thresholding algorithms segment bright objects as foreground. To align with this, the image is inverted:
$$I_{inv}(x,y) = 255 - I_{smooth}(x,y)$$
Otsu's binarization is then applied to automatically compute the optimal threshold separating the dark spills (now bright in $I_{inv}$) from the surrounding water background:
$$\text{Threshold}, I_{thresh} = \text{Threshold\_Otsu}(I_{inv})$$

### Step 3: Morphological Opening
To remove high-frequency isolated noise points (radar speckles) in the binary mask, a morphological **opening** operation (erosion followed by dilation) is performed using a $5\times5$ rectangular structuring element:
$$I_{open} = (I_{thresh} \ominus K_{5\times5}) \oplus K_{5\times5}$$

### Step 4: Sure Background Extraction
The opened mask is dilated using the same structuring element to determine the boundaries that are *guaranteed* to be background ocean:
$$\text{Sure\_BG} = I_{open} \oplus K_{5\times5}$$

### Step 5: Sure Foreground Extraction (Distance Transform)
To find the cores of the oil spills, a Euclidean Distance Transform ($L_2$ norm) is computed on the opened mask:
$$DT(x,y) = \min_{(x_b,y_b) \in I_{open}^c} \sqrt{(x - x_b)^2 + (y - y_b)^2}$$
The local maxima of the distance transform represent the pixels furthest from the ocean boundaries. These are thresholded at $20\%$ of the maximum distance value to define the sure foreground objects:
$$\text{Sure\_FG} = \text{Threshold}(DT, 0.2 \cdot \max(DT))$$

### Step 6: Unknown Region & Connected Components
- The **Unknown Region** represents the transition boundaries where the watershed algorithm will flood:
  $$\text{Unknown} = \text{Sure\_BG} - \text{Sure\_FG}$$
- **Connected Components** are computed on the $\text{Sure\_FG}$ mask to assign a unique integer ID to each distinct oil spill region:
  $$\text{Labels}, \text{Num} = \text{ConnectedComponents}(\text{Sure\_FG})$$

### Step 7: Marker Grid Assembly
Watershed requires a 32-bit signed integer marker grid. The grid is constructed as follows:
1. Increment all connected component labels by $1$ (so that the sure background gets label $1$, and foreground components get labels $\ge 2$).
2. Set pixels belonging to the $\text{Unknown}$ boundary region to label $0$.

### Step 8: Watershed Flooding
OpenCV's `cv2.watershed` takes the input color BGR image and the marker grid, treating pixel color gradients as topological hills and valleys. Water is simulated to rise from the labeled markers. The boundaries where rising water from different markers meet are marked with a value of $-1$:
$$\text{Markers}_{out} = \text{watershed}(I_{bgr}, \text{Markers}_{in})$$

### Step 9: Post-Processing
The output marker grid is converted back to a binary mask where foreground oil spill regions (labels $\ge 2$) are set to `255` (foreground) and boundary/background regions (labels $\le 1$) are set to `0` (background).

---

## 3. Technical Strengths & Limitations

- **Strengths**:
  - **Speckle Tolerance**: Morphological opening and distance transforms successfully filter out small speckle anomalies.
  - **Multi-Object Segmentation**: Unlike Region Growing, Watershed segmentations naturally expand from multiple markers concurrently, allowing it to segment disjoint oil spills across the image.
- **Limitations**:
  - **Over-segmentation**: If the smoothing filter is insufficient, minor intensity variations can create local distance transform peaks, leading to over-segmentation.
  - **Boundary Shifts**: If the distance transform threshold is set too high or low, the markers will be shifted, resulting in sub-optimal boundary ridge locations.

---

## 4. Intermediate Stage Outputs

To assist in debugging and algorithm validation, the pipeline saves all intermediate processing stages of the first validation image to the [Models/Conventional/water_shed/stage_outputs/](file:///e:/He_is_enough03%20X%20Uniqo%20X%20Tech%20X%20Dreams/Academic/Digital%20Image%20Processing/Project/OilSpilSeg/Models/Conventional/water_shed/stage_outputs/) directory:

1. `01_grayscale.png`: The original image converted to grayscale.
2. `02_smoothed.png`: The grayscale image after applying a $5\times 5$ Gaussian kernel filter (mitigates speckle noise).
3. `03_inverted.png`: The smoothed image inverted ($255 - I$) to represent the dark spill as bright.
4. `04_otsu_threshold.png`: Binary output from Otsu's thresholding.
5. `05_morphological_opening.png`: Cleaned binary mask after a morphological opening ($5\times 5$ rectangular kernel) to strip outlying noise spots.
6. `06_sure_background.png`: Sure background area generated by dilating the opened mask.
7. `07_distance_transform.png`: Grayscale visualization of the Euclidean distance transform (brighter pixels represent centers furthest from water borders).
8. `08_sure_foreground.png`: Sure foreground area generated by thresholding the distance transform at $20\%$ of its maximum.
9. `09_unknown_region.png`: The boundary region defined as $\text{Sure\_BG} - \text{Sure\_FG}$ where boundaries are uncertain.
10. `10_markers_before_watershed.png`: Jet-colormap visualization of the 32-bit marker grid initialized prior to flooding.
11. `11_markers_after_watershed.png`: Jet-colormap visualization of the marker grid after the watershed flooding algorithm completes.
12. `12_watershed_boundaries.png`: Red watershed boundary lines overlaid on the original color image.
13. `13_final_segmented_mask.png`: Final thresholded binary segmentation mask (values `0` and `255`).

*Insight*: The red boundaries in `12_watershed_boundaries.png` show the precise ridge where rising waters from the sure foreground spill marker met the rising waters from the sure background ocean marker.
