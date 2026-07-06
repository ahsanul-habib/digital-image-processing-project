import os
import cv2
import numpy as np
import argparse
import torch
import matplotlib.pyplot as plt
from model import UNet
from scipy.ndimage import binary_erosion, distance_transform_edt

def find_workspace_root():
    """
    Dynamically finds the workspace root directory by looking for the 'Dataset' folder
    upwards from the script's directory.
    """
    current_dir = os.path.abspath(os.path.dirname(__file__))
    while current_dir:
        if os.path.isdir(os.path.join(current_dir, "Dataset")):
            return current_dir
        parent_dir = os.path.dirname(current_dir)
        if parent_dir == current_dir:
            break
        current_dir = parent_dir
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate U-Net Segmentation Model on Oil Spill Dataset")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to evaluate on (cuda/cpu, default: auto-detect)")
    parser.add_argument("--num-images", type=str, default="all",
                        help="Number of validation images to evaluate (e.g. 50, 100, or 'all', default: all)")
    parser.add_argument("--save-plots", type=int, default=5,
                        help="Number of validation sample plots to save in visuals/ directory (default: 5)")
    return parser.parse_args()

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

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Evaluating on device: {device}")
    
    # Paths
    workspace_root = find_workspace_root()
    img_dir = os.path.join(workspace_root, "Dataset", "images", "val")
    mask_dir = os.path.join(workspace_root, "Dataset", "masks", "val")
    checkpoint_path = os.path.join(workspace_root, "Models", "NN", "unet", "checkpoints", "best_model.pth")
    visuals_dir = os.path.join(workspace_root, "Models", "NN", "unet", "visuals")
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Trained model checkpoint '{checkpoint_path}' not found. Please train the model first.")
        return
    if not os.path.exists(img_dir):
        print(f"Error: Validation images directory '{img_dir}' not found.")
        return
    if not os.path.exists(mask_dir):
        print(f"Error: Validation masks directory '{mask_dir}' not found.")
        return
        
    # Load checkpoint
    print(f"Loading U-Net model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    init_features = checkpoint.get('init_features', 16)
    
    model = UNet(in_channels=1, out_channels=1, init_features=init_features)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    img_files = sorted(os.listdir(img_dir))
    
    # Select subset of images if requested
    if args.num_images != "all":
        try:
            num = int(args.num_images)
            img_files = img_files[:num]
            print(f"Evaluating a subset of {num} validation images.")
        except ValueError:
            print(f"Invalid value for --num-images: '{args.num_images}'. Evaluating all images.")
    else:
        print(f"Evaluating all {len(img_files)} validation images.")
        
    # Metrics accumulator
    metrics_list = []
    
    # Create visuals directory
    if args.save_plots > 0:
        os.makedirs(visuals_dir, exist_ok=True)
        
    saved_plots_count = 0
    
    for i, name in enumerate(img_files):
        img_path = os.path.join(img_dir, name)
        mask_path = os.path.join(mask_dir, name)
        
        # Read image
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"Warning: Could not read image '{img_path}'")
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Read mask
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            print(f"Warning: Could not read mask '{mask_path}'")
            continue
            
        # Ensure mask is strictly 0 and 1 class labels
        gt_binary = (gt_mask > 0).astype(np.uint8)
        
        # Normalize and convert image to PyTorch tensor shape (1, 1, H, W)
        img_normalized = img_gray.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        
        # Model forward pass
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.sigmoid(logits)
            pred_prob = probs.squeeze().cpu().numpy()
            
        # Threshold probability map at 0.5 to get binary prediction mask (0 or 1)
        pred_binary = (pred_prob > 0.5).astype(np.uint8)
        
        # Compute metrics
        metrics = compute_segmentation_metrics(gt_binary, pred_binary)
        metrics_list.append(metrics)
        
        # Save visualization plots for the first N samples with foreground oil spill
        if args.save_plots > 0 and saved_plots_count < args.save_plots and np.sum(gt_binary) > 0:
            saved_plots_count += 1
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Subplot 1: Original Image
            axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            axes[0].set_title(f"Original Image: {name}")
            axes[0].axis('off')
            
            # Subplot 2: Segmented Mask by U-Net (scaled to 0-255 for display)
            axes[1].imshow(pred_binary * 255, cmap='gray', vmin=0, vmax=255)
            axes[1].set_title("Segmented by U-Net")
            axes[1].axis('off')
            
            # Subplot 3: Ground Truth Mask (scaled to 0-255 for display)
            axes[2].imshow(gt_binary * 255, cmap='gray', vmin=0, vmax=255)
            axes[2].set_title("Annotated Mask")
            axes[2].axis('off')
            
            plt.tight_layout()
            plot_path = os.path.join(visuals_dir, f"visual_{name}")
            plt.savefig(plot_path, bbox_inches='tight')
            plt.close()
            print(f"  Saved visual comparison plot to {plot_path}")
            
    if len(metrics_list) == 0:
        print("Error: No validation samples were evaluated successfully.")
        return
        
    # Calculate averages
    avg_metrics = {}
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list]
        avg_metrics[key] = np.mean(values)
        
    print("\n" + "="*45)
    print("      EVALUATION METRICS RESULTS (AVERAGE)")
    print("="*45)
    print(f"F1 Score (Dice Coeff) : {avg_metrics['f1']:.4f}")
    print(f"IoU (Foreground)      : {avg_metrics['iou']:.4f}")
    print(f"IoU (Background)      : {avg_metrics['iou_bg']:.4f}")
    print(f"Mean IoU (mIoU)       : {avg_metrics['mean_iou']:.4f}")
    print(f"Precision             : {avg_metrics['precision']:.4f}")
    print(f"Recall                : {avg_metrics['recall']:.4f}")
    print(f"Pixel Accuracy        : {avg_metrics['pixel_accuracy']:.4f}")
    print(f"Boundary IoU          : {avg_metrics['boundary_iou']:.4f}")
    print(f"Avg Surface Distance  : {avg_metrics['avg_surface_distance']:.4f} pixels")
    print("="*45)

if __name__ == "__main__":
    main()
