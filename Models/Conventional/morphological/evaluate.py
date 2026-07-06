import os
import cv2
import numpy as np
import argparse
import matplotlib.pyplot as plt
from morphological import canny_morphological_segmentation, compute_segmentation_metrics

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
    parser = argparse.ArgumentParser(description="Evaluate Canny Morphological Segmentation on Oil Spill Validation Set")
    parser.add_argument("--smooth", type=str, default="True",
                        help="Apply Gaussian smoothing filter before segmentation (True/False, default: True)")
    parser.add_argument("--blur-kernel", type=int, default=5,
                        help="Gaussian blur kernel size (default: 5)")
    parser.add_argument("--canny-min", type=int, default=80,
                        help="Canny minimum threshold (default: 80)")
    parser.add_argument("--canny-max", type=int, default=200,
                        help="Canny maximum threshold (default: 200)")
    parser.add_argument("--close-kernel", type=int, default=3,
                        help="Morphological closing kernel size (default: 3)")
    parser.add_argument("--close-iters", type=int, default=1,
                        help="Morphological closing iterations (default: 1)")
    parser.add_argument("--min-area", type=int, default=20,
                        help="Minimum contour area to filter noise (default: 20)")
    parser.add_argument("--num-images", type=str, default="all",
                        help="Number of validation images to evaluate (e.g. 50, 100, or 'all', default: all)")
    parser.add_argument("--save-plots", type=int, default=5,
                        help="Number of validation sample plots to save in visuals/ directory (default: 5)")
    return parser.parse_args()

def main():
    args = parse_args()
    workspace_root = find_workspace_root()
    img_dir = os.path.join(workspace_root, "Dataset", "images", "val")
    mask_dir = os.path.join(workspace_root, "Dataset", "masks", "val")
    visuals_dir = os.path.join(workspace_root, "Models", "Conventional", "morphological", "visuals")
    
    if not os.path.exists(img_dir):
        print(f"Error: Validation images directory '{img_dir}' not found.")
        return
    if not os.path.exists(mask_dir):
        print(f"Error: Validation masks directory '{mask_dir}' not found.")
        return
        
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
        
    smooth_flag = args.smooth.lower() == "true"
    print(f"Parameters: Smoothing = {smooth_flag}, Blur Kernel = {args.blur_kernel}, "
          f"Canny = ({args.canny_min}, {args.canny_max}), "
          f"Morphological Close = {args.close_kernel}x{args.close_kernel} (Iters: {args.close_iters}), "
          f"Min Area Filter = {args.min_area} px")
    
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
            
        # Ensure mask is strictly 0 and 1 class labels (supports both 0/1 and 0/255 formats)
        gt_binary = (gt_mask > 0).astype(np.uint8)
        
        # Run segmentation
        segmented = canny_morphological_segmentation(
            img_gray=img_gray,
            smooth=smooth_flag,
            blur_kernel=args.blur_kernel,
            canny_min=args.canny_min,
            canny_max=args.canny_max,
            close_kernel=args.close_kernel,
            close_iters=args.close_iters,
            min_area=args.min_area
        )
        
        # Convert segmented to 0/1 for metrics
        pred_binary = (segmented > 0).astype(np.uint8)
        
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
            
            # Subplot 2: Segmented Mask by Canny Morphological Pipeline
            axes[1].imshow(segmented, cmap='gray', vmin=0, vmax=255)
            axes[1].set_title("Canny Morphological Mask")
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
