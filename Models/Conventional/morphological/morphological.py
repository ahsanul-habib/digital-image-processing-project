import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

# === [STAGES_VISUALIZER_GLOBALS_START] ===
stages_saved = False
# === [STAGES_VISUALIZER_GLOBALS_END] ===

def canny_morphological_segmentation(img_gray, smooth=True, blur_kernel=5, 
                                     canny_min=80, canny_max=200, 
                                     close_kernel=3, close_iters=1,
                                     min_area=20, max_area_ratio=0.8):
    """
    Applies the Canny + Morphological Closing + Contour Filling segmentation pipeline.
    
    Args:
        img_gray (np.ndarray): Grayscale input image (uint8).
        smooth (bool): Apply Gaussian smoothing filter.
        blur_kernel (int): Odd integer for Gaussian blur kernel size.
        canny_min (int): Minimum threshold for Canny edge detector.
        canny_max (int): Maximum threshold for Canny edge detector.
        close_kernel (int): Structuring element size for morphological closing.
        close_iters (int): Number of morphological closing iterations.
        min_area (int): Minimum contour area in pixels to keep (removes speckle noise).
        max_area_ratio (float): Maximum area ratio relative to image size to prevent full image fills.
        
    Returns:
        np.ndarray: Binary segmentation mask (0 or 255).
    """
    global stages_saved
    h, w = img_gray.shape
    
    # === [STAGES_VISUALIZER_START] ===
    save_stages = not stages_saved
    if save_stages:
        import os
        stages_saved = True
        stage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_outputs")
        os.makedirs(stage_dir, exist_ok=True)
        cv2.imwrite(os.path.join(stage_dir, "01_grayscale.png"), img_gray)
    # === [STAGES_VISUALIZER_END] ===
    
    # 1. Noise Reduction
    if smooth:
        # Ensure kernel size is odd
        bk = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        img_processed = cv2.GaussianBlur(img_gray, (bk, bk), 0)
    else:
        img_processed = img_gray
        
    # === [STAGES_VISUALIZER_SMOOTH_START] ===
    if save_stages:
        cv2.imwrite(os.path.join(stage_dir, "02_smoothed.png"), img_processed)
    # === [STAGES_VISUALIZER_SMOOTH_END] ===
        
    # 2. Invert image (keeps pipeline consistent with other models)
    img_processed = 255 - img_processed
    
    # === [STAGES_VISUALIZER_INV_START] ===
    if save_stages:
        cv2.imwrite(os.path.join(stage_dir, "03_inverted.png"), img_processed)
    # === [STAGES_VISUALIZER_INV_END] ===
    
    # 3. Canny Edge Detection
    edges = cv2.Canny(img_processed, canny_min, canny_max)
    
    # === [STAGES_VISUALIZER_CANNY_START] ===
    if save_stages:
        cv2.imwrite(os.path.join(stage_dir, "04_canny_edges.png"), edges)
    # === [STAGES_VISUALIZER_CANNY_END] ===
    
    # 3. Morphological Closing (Bridge the tiny 1-pixel edge gaps)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=close_iters)
    
    # === [STAGES_VISUALIZER_CLOSE_START] ===
    if save_stages:
        cv2.imwrite(os.path.join(stage_dir, "05_closed_edges.png"), closed_edges)
    # === [STAGES_VISUALIZER_CLOSE_END] ===
    
    # Force closure of border-touching contours by drawing a 1-pixel white border around the edge map
    closed_edges[0, :] = 255
    closed_edges[-1, :] = 255
    closed_edges[:, 0] = 255
    closed_edges[:, -1] = 255
    
    # 4. Contour Detection (Retrieve all contours using RETR_LIST to allow internal/border-closed loops)
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. Region Filtering & Filling
    mask = np.zeros_like(img_gray, dtype=np.uint8)
    limit_max_area = max_area_ratio * h * w
    
    filtered_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        # Ignore tiny speckle noise loops and massive border loops
        if min_area <= area < limit_max_area:
            filtered_contours.append(c)
            
    # === [STAGES_VISUALIZER_CONTOURS_START] ===
    if save_stages:
        contour_vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(contour_vis, filtered_contours, -1, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(stage_dir, "06_contours_drawn.png"), contour_vis)
    # === [STAGES_VISUALIZER_CONTOURS_END] ===
            
    # Draw solid white inside the valid contour loops
    cv2.drawContours(mask, filtered_contours, -1, 255, thickness=cv2.FILLED)
    
    # === [STAGES_VISUALIZER_FINAL_START] ===
    if save_stages:
        cv2.imwrite(os.path.join(stage_dir, "07_final_mask.png"), mask)
        print(f"--> Saved all intermediate stage outputs to folder: '{stage_dir}'")
    # === [STAGES_VISUALIZER_FINAL_END] ===
    
    return mask

# --- Metrics Implementation ---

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
