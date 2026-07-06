import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

def generate_markers_gt_guided(gt_binary, kernel_size=5):
    """
    Generates markers for Watershed guided by the ground truth mask.
    
    Args:
        gt_binary (np.ndarray): Binary ground truth mask (0 and 1).
        kernel_size (int): Kernel size for morphology operations.
        
    Returns:
        np.ndarray: 32-bit signed integer markers.
    """
    # Morphological kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    
    # Sure Foreground: Erode the ground truth mask
    sure_fg = cv2.erode(gt_binary, kernel, iterations=1)
    
    # If sure foreground becomes empty (spill too small), fallback to non-eroded mask
    if np.sum(sure_fg) == 0 and np.sum(gt_binary) > 0:
        sure_fg = gt_binary.copy()
        
    # Sure Background: Dilate the ground truth mask and invert it
    dilated_fg = cv2.dilate(gt_binary, kernel, iterations=2)
    sure_bg = 1 - dilated_fg
    
    # Unknown region (boundary area where watershed will flood)
    unknown = 1 - sure_fg - sure_bg
    
    # Create markers (must be int32)
    markers = np.zeros_like(gt_binary, dtype=np.int32)
    
    # Labeled regions: sure background = 1, sure foreground = 2
    markers[sure_bg == 1] = 1
    markers[sure_fg == 1] = 2
    markers[unknown == 1] = 0
    
    return markers

def generate_markers_unsupervised(img_processed, kernel_size=5):
    """
    Generates markers for Watershed automatically from the image (Otsu threshold + morphology).
    
    Args:
        img_processed (np.ndarray): Grayscale processed image (uint8).
        kernel_size (int): Morphological kernel size.
        
    Returns:
        np.ndarray: 32-bit signed integer markers.
    """
    # Invert the image because oil spills are dark and we want to threshold them as foreground
    # Otsu's thresholding automatically calculates the optimal threshold value
    _, thresh = cv2.threshold(img_processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological opening to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Sure Background area: Dilate the opening mask
    sure_bg = cv2.dilate(opening, kernel, iterations=2)
    
    # Sure Foreground area: Distance transform thresholding
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    max_dist = dist_transform.max()
    
    if max_dist > 0:
        _, sure_fg_mask = cv2.threshold(dist_transform, 0.2 * max_dist, 255, 0)
        sure_fg_mask = sure_fg_mask.astype(np.uint8)
    else:
        sure_fg_mask = np.zeros_like(opening)
        
    # Unknown region: sure background minus sure foreground
    unknown = cv2.subtract(sure_bg, sure_fg_mask)
    
    # Label foreground components
    _, markers = cv2.connectedComponents(sure_fg_mask)
    
    # Add 1 to all labels so that background is 1, not 0
    markers = markers + 1
    
    # Mark unknown region as 0
    markers[unknown == 255] = 0
    
    return markers

# === [STAGES_VISUALIZER_GLOBALS_START] ===
stages_saved = False
# === [STAGES_VISUALIZER_GLOBALS_END] ===

def watershed_segmentation(img_gray, gt_binary=None, strategy="unsupervised", smooth=True):
    """
    Applies marker-based Watershed segmentation.
    
    Args:
        img_gray (np.ndarray): Grayscale image (uint8).
        gt_binary (np.ndarray): Optional ground truth mask for gt_guided strategy.
        strategy (str): "unsupervised" or "gt_guided".
        smooth (bool): Apply Gaussian smoothing filter before segmentation.
        
    Returns:
        np.ndarray: Segmented binary image with values 0 (background) and 255 (foreground).
    """
    global stages_saved
    
    # Preprocessing
    if smooth:
        img_processed = cv2.GaussianBlur(img_gray, (5, 5), 0)
    else:
        img_processed = img_gray
        
    # Generate markers
    if strategy == "gt_guided" and gt_binary is not None:
        markers = generate_markers_gt_guided(gt_binary)
    else:
        markers = generate_markers_unsupervised(img_processed)
        
    # # === [STAGES_VISUALIZER_START] ===
    # save_stages = not stages_saved
    # if save_stages:
    #     import os
    #     stages_saved = True
    #     stage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_outputs")
    #     os.makedirs(stage_dir, exist_ok=True)
    #     # 1. Grayscale
    #     cv2.imwrite(os.path.join(stage_dir, "01_grayscale.png"), img_gray)
    #     # 2. Processed/Smoothed
    #     cv2.imwrite(os.path.join(stage_dir, "02_smoothed.png"), img_processed)
    #     # 3. Inverted Processed
    #     img_inv = 255 - img_processed
    #     cv2.imwrite(os.path.join(stage_dir, "03_inverted.png"), img_inv)
        
    #     # Re-run unsupervised marker extraction steps for intermediate file saving
    #     _, thresh = cv2.threshold(img_inv, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    #     cv2.imwrite(os.path.join(stage_dir, "04_otsu_threshold.png"), thresh)
        
    #     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    #     opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    #     cv2.imwrite(os.path.join(stage_dir, "05_morphological_opening.png"), opening)
        
    #     sure_bg = cv2.dilate(opening, kernel, iterations=1)
    #     cv2.imwrite(os.path.join(stage_dir, "06_sure_background.png"), sure_bg)
        
    #     dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    #     dist_vis = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    #     cv2.imwrite(os.path.join(stage_dir, "07_distance_transform.png"), dist_vis)
        
    #     max_dist = dist_transform.max()
    #     if max_dist > 0:
    #         _, sure_fg_mask = cv2.threshold(dist_transform, 0.2 * max_dist, 255, 0)
    #         sure_fg_mask = sure_fg_mask.astype(np.uint8)
    #     else:
    #         sure_fg_mask = np.zeros_like(opening)
    #     cv2.imwrite(os.path.join(stage_dir, "08_sure_foreground.png"), sure_fg_mask)
        
    #     unknown = cv2.subtract(sure_bg, sure_fg_mask)
    #     cv2.imwrite(os.path.join(stage_dir, "09_unknown_region.png"), unknown)
        
    #     # Colorize marker grid for visualization
    #     markers_vis_before = cv2.normalize(markers.copy(), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    #     markers_color_before = cv2.applyColorMap(markers_vis_before, cv2.COLORMAP_JET)
    #     cv2.imwrite(os.path.join(stage_dir, "10_markers_before_watershed.png"), markers_color_before)
    # # === [STAGES_VISUALIZER_END] ===
        
    # OpenCV watershed requires 3-channel BGR image
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    
    # Apply watershed (modifies markers in-place)
    cv2.watershed(img_bgr, markers)
    
    # markers > 1 corresponds to foreground regions (since background marker is 1, boundaries are -1)
    segmented = np.zeros_like(img_gray, dtype=np.uint8)
    segmented[markers > 1] = 255
    
    # # === [STAGES_VISUALIZER_AFTER_START] ===
    # if save_stages:
    #     # Markers after watershed (boundaries are -1)
    #     markers_vis_after = cv2.normalize(markers, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    #     markers_color_after = cv2.applyColorMap(markers_vis_after, cv2.COLORMAP_JET)
    #     cv2.imwrite(os.path.join(stage_dir, "11_markers_after_watershed.png"), markers_color_after)
        
    #     # Watershed boundaries overlaid on original color image
    #     img_watershed_boundary = img_bgr.copy()
    #     img_watershed_boundary[markers == -1] = [0, 0, 255] # Red lines for boundaries
    #     cv2.imwrite(os.path.join(stage_dir, "12_watershed_boundaries.png"), img_watershed_boundary)
        
    #     # Final segmentation mask
    #     cv2.imwrite(os.path.join(stage_dir, "13_final_segmented_mask.png"), segmented)
    #     print(f"--> Saved all intermediate stage outputs to folder: '{stage_dir}'")
    # # === [STAGES_VISUALIZER_AFTER_END] ===
    
    return segmented, markers

# --- Evaluation Metrics ---

def compute_segmentation_metrics(gt, pred, boundary_d=3):
    """
    Computes all standard segmentation evaluation metrics.
    """
    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)
    
    tp = np.sum(gt_bool & pred_bool)
    fp = np.sum(~gt_bool & pred_bool)
    fn = np.sum(gt_bool & ~pred_bool)
    tn = np.sum(~gt_bool & ~pred_bool)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    
    iou_fg = tp / (tp + fp + fn + 1e-8)
    iou_bg = tn / (tn + fp + fn + 1e-8)
    mean_iou = (iou_fg + iou_bg) / 2.0
    
    pixel_accuracy = (tp + tn) / gt.size
    
    biou = compute_boundary_iou(gt_bool, pred_bool, boundary_d)
    assd = compute_avg_surface_distance(gt_bool, pred_bool)
    
    return {
        'f1': f1,
        'iou': iou_fg,
        'iou_bg': iou_bg,
        'mean_iou': mean_iou,
        'precision': precision,
        'recall': recall,
        'pixel_accuracy': pixel_accuracy,
        'boundary_iou': biou,
        'avg_surface_distance': assd
    }

def compute_boundary_iou(gt_bool, pred_bool, d=3):
    y, x = np.ogrid[-d:d+1, -d:d+1]
    kernel = x**2 + y**2 <= d**2
    
    gt_erode = binary_erosion(gt_bool, structure=kernel)
    gt_boundary = gt_bool & ~gt_erode
    
    pred_erode = binary_erosion(pred_bool, structure=kernel)
    pred_boundary = pred_bool & ~pred_erode
    
    intersection = np.sum(gt_boundary & pred_boundary)
    union = np.sum(gt_boundary) + np.sum(pred_boundary) - intersection
    
    if union == 0:
        return 1.0 if np.sum(gt_bool) == np.sum(pred_bool) else 0.0
    return intersection / union

def get_boundary(mask_bool):
    kernel = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)
    eroded = binary_erosion(mask_bool, structure=kernel)
    return mask_bool & ~eroded

def compute_avg_surface_distance(gt_bool, pred_bool):
    gt_b = get_boundary(gt_bool)
    pred_b = get_boundary(pred_bool)
    
    if np.sum(gt_b) == 0 and np.sum(pred_b) == 0:
        return 0.0
        
    diagonal = np.sqrt(gt_bool.shape[0]**2 + gt_bool.shape[1]**2)
    if np.sum(gt_b) == 0 or np.sum(pred_b) == 0:
        return diagonal
        
    dt_gt = distance_transform_edt(~gt_b)
    dt_pred = distance_transform_edt(~pred_b)
    
    sum_dist_pred_to_gt = np.sum(dt_gt[pred_b])
    sum_dist_gt_to_pred = np.sum(dt_pred[gt_b])
    
    assd = (sum_dist_pred_to_gt + sum_dist_gt_to_pred) / (np.sum(gt_b) + np.sum(pred_b))
    return assd
