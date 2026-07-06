import numpy as np
import cv2
from scipy.ndimage import binary_erosion, distance_transform_edt

# === [STAGES_VISUALIZER_GLOBALS_START] ===
stages_saved = False
# === [STAGES_VISUALIZER_GLOBALS_END] ===

def region_growing(image, seed_point, threshold=10):
    """
    Applies the region growing segmentation algorithm from a starting seed point.
    
    Args:
        image (np.ndarray): Grayscale image (uint8).
        seed_point (tuple): Starting coordinate (row, col).
        threshold (int): Max intensity difference from seed value to group a pixel.
        
    Returns:
        np.ndarray: Segmented binary image with values 0 (background) and 255 (foreground).
    """
    global stages_saved
    
    rows, cols = image.shape
    segmented = np.zeros((rows, cols), np.uint8)
    visited = np.zeros((rows, cols), dtype=bool)
    
    # Ensure seed point is inside bounds
    r, c = seed_point
    if not (0 <= r < rows and 0 <= c < cols):
        return segmented
        
    seed_value = int(image[r, c])
    stack = [seed_point]
    
    # # === [STAGES_VISUALIZER_START] ===
    # save_stages = not stages_saved
    # if save_stages:
    #     import os
    #     stages_saved = True
    #     stage_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_outputs")
    #     os.makedirs(stage_dir, exist_ok=True)
    #     # 1. Processed/Smoothed Image
    #     cv2.imwrite(os.path.join(stage_dir, "01_smoothed.png"), image)
    #     # 2. Seed Point Highlighted
    #     seed_vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    #     cv2.circle(seed_vis, (c, r), 3, (0, 0, 255), -1)
    #     cv2.imwrite(os.path.join(stage_dir, "02_seed_point.png"), seed_vis)
    #     # 3. Difference Map (Absolute intensity difference from seed value)
    #     diff_map = np.abs(image.astype(np.float32) - seed_value)
    #     diff_vis = cv2.normalize(diff_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    #     cv2.imwrite(os.path.join(stage_dir, "03_difference_map.png"), diff_vis)
    # # === [STAGES_VISUALIZER_END] ===
    
    while stack:
        x, y = stack.pop()
        
        if visited[x, y]:
            continue
        visited[x, y] = True
        
        # Check intensity difference compared to the seed point
        if abs(int(image[x, y]) - seed_value) <= threshold:
            segmented[x, y] = 255
            
            # Add neighbors (4-connectivity)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx = x + dx
                ny = y + dy
                if 0 <= nx < rows and 0 <= ny < cols:
                    if not visited[nx, ny]:
                        stack.append((nx, ny))
                        
    # # === [STAGES_VISUALIZER_AFTER_START] ===
    # if save_stages:
    #     cv2.imwrite(os.path.join(stage_dir, "04_final_segmented_mask.png"), segmented)
    #     print(f"--> Saved all intermediate stage outputs to folder: '{stage_dir}'")
    # # === [STAGES_VISUALIZER_AFTER_END] ===
                        
    return segmented

def get_seed_point(gt_mask, strategy='distance_transform', fallback=(128, 128)):
    """
    Selects a seed point based on the selected strategy.
    
    Args:
        gt_mask (np.ndarray): Binary ground truth mask (0 and 1 values).
        strategy (str): 'fixed', 'centroid', or 'distance_transform'.
        fallback (tuple): Default seed point if mask is empty or fixed strategy is used.
        
    Returns:
        tuple: (row, col) seed coordinate.
    """
    if np.sum(gt_mask) == 0:
        return fallback
        
    if strategy == 'fixed':
        return fallback
        
    elif strategy == 'distance_transform':
        # Compute distance transform of the mask to find the "deepest" point
        dt = distance_transform_edt(gt_mask)
        max_val = np.max(dt)
        if max_val == 0:
            return fallback
        max_coords = np.argwhere(dt == max_val)
        # In case of ties, select the one closest to the centroid of max_coords
        centroid = np.mean(max_coords, axis=0)
        distances = np.sum((max_coords - centroid)**2, axis=1)
        best_idx = np.argmin(distances)
        return tuple(max_coords[best_idx].astype(int))
        
    elif strategy == 'centroid':
        # Centroid coordinate (may fall outside of mask for non-convex shapes)
        y_coords, x_coords = np.where(gt_mask == 1)
        cy, cx = np.mean(y_coords), np.mean(x_coords)
        # Find the coordinate inside the mask that is closest to the centroid
        coords = np.stack([y_coords, x_coords], axis=1)
        distances = np.sum((coords - [cy, cx])**2, axis=1)
        best_idx = np.argmin(distances)
        return tuple(coords[best_idx].astype(int))
        
    else:
        raise ValueError(f"Unknown seed strategy: {strategy}")

# --- Evaluation Metrics ---

def compute_segmentation_metrics(gt, pred, boundary_d=3):
    """
    Computes all standard segmentation evaluation metrics.
    
    Args:
        gt (np.ndarray): Ground truth binary mask (0 and 1).
        pred (np.ndarray): Predicted binary mask (0 and 1).
        boundary_d (int): Boundary parameter for Boundary IoU (2% of image diagonal is standard).
        
    Returns:
        dict: A dictionary of metrics.
    """
    # Ensure correct boolean types for metric computation to avoid indexing bugs
    gt_bool = gt.astype(bool)
    pred_bool = pred.astype(bool)
    
    # Basic metrics
    tp = np.sum(gt_bool & pred_bool)
    fp = np.sum(~gt_bool & pred_bool)
    fn = np.sum(gt_bool & ~pred_bool)
    tn = np.sum(~gt_bool & ~pred_bool)
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)
    
    # Class-specific IoUs
    iou_fg = tp / (tp + fp + fn + 1e-8) # Foreground (Oil Spill) IoU
    iou_bg = tn / (tn + fp + fn + 1e-8) # Background (Water) IoU
    mean_iou = (iou_fg + iou_bg) / 2.0
    
    pixel_accuracy = (tp + tn) / gt.size
    
    # Boundary IoU
    biou = compute_boundary_iou(gt_bool, pred_bool, boundary_d)
    
    # Average Surface Distance (ASSD)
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
    """
    Computes the Boundary IoU within distance 'd' from the boundary.
    """
    y, x = np.ogrid[-d:d+1, -d:d+1]
    kernel = x**2 + y**2 <= d**2
    
    # Extract boundaries
    gt_erode = binary_erosion(gt_bool, structure=kernel)
    gt_boundary = gt_bool & ~gt_erode
    
    pred_erode = binary_erosion(pred_bool, structure=kernel)
    pred_boundary = pred_bool & ~pred_erode
    
    intersection = np.sum(gt_boundary & pred_boundary)
    union = np.sum(gt_boundary) + np.sum(pred_boundary) - intersection
    
    if union == 0:
        # If both masks are empty/have no boundary pixels
        return 1.0 if np.sum(gt_bool) == np.sum(pred_bool) else 0.0
    return intersection / union

def get_boundary(mask_bool):
    kernel = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=bool)
    eroded = binary_erosion(mask_bool, structure=kernel)
    return mask_bool & ~eroded

def compute_avg_surface_distance(gt_bool, pred_bool):
    """
    Computes the Average Symmetric Surface Distance (ASSD) between the boundaries of gt and pred.
    """
    gt_b = get_boundary(gt_bool)
    pred_b = get_boundary(pred_bool)
    
    # If both have no boundaries (i.e. both are empty backgrounds)
    if np.sum(gt_b) == 0 and np.sum(pred_b) == 0:
        return 0.0
        
    # If one of them has no boundary (e.g. prediction is empty but gt is not, or vice versa)
    # We penalize with the image diagonal as a fallback distance
    diagonal = np.sqrt(gt_bool.shape[0]**2 + gt_bool.shape[1]**2)
    if np.sum(gt_b) == 0 or np.sum(pred_b) == 0:
        return diagonal
        
    # Compute distance transforms
    # distance_transform_edt computes distances to zero pixels
    # Since we want distance to boundary (True), we invert the boundary masks (~gt_b)
    dt_gt = distance_transform_edt(~gt_b)
    dt_pred = distance_transform_edt(~pred_b)
    
    # Average symmetric surface distance (ASSD)
    sum_dist_pred_to_gt = np.sum(dt_gt[pred_b])
    sum_dist_gt_to_pred = np.sum(dt_pred[gt_b])
    
    assd = (sum_dist_pred_to_gt + sum_dist_gt_to_pred) / (np.sum(gt_b) + np.sum(pred_b))
    return assd
