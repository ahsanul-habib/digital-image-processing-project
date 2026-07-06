import os
import cv2
import numpy as np
import argparse
from watershed import watershed_segmentation

def parse_args():
    parser = argparse.ArgumentParser(description="Test Watershed Segmentation on an arbitrary image path.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to the input image file (grayscale or BGR)")
    parser.add_argument("--output", type=str, default="output_segmentation.png",
                        help="Path to save the output segmented binary mask (default: output_segmentation.png)")
    parser.add_argument("--strategy", type=str, default="unsupervised",
                        choices=["unsupervised", "gt_guided"],
                        help="Marker strategy to use (default: unsupervised)")
    parser.add_argument("--mask", type=str, default=None,
                        help="Path to the ground truth mask file (required only if strategy is 'gt_guided')")
    parser.add_argument("--smooth", type=str, default="True",
                        help="Apply Gaussian smoothing filter before segmentation (True/False, default: True)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Validate paths
    if not os.path.exists(args.image):
        print(f"Error: Input image file '{args.image}' does not exist.")
        return
        
    if args.strategy == "gt_guided":
        if args.mask is None:
            print("Error: Ground truth --mask path is required when using the 'gt_guided' strategy.")
            return
        if not os.path.exists(args.mask):
            print(f"Error: Ground truth mask file '{args.mask}' does not exist.")
            return
            
    # 2. Read input image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: Could not read image from '{args.image}'")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 3. Read ground truth mask if gt_guided
    gt_binary = None
    if args.strategy == "gt_guided":
        gt_mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            print(f"Error: Could not read mask from '{args.mask}'")
            return
        gt_binary = (gt_mask > 0).astype(np.uint8)
        
    # 4. Run segmentation
    smooth_flag = args.smooth.lower() == "true"
    print(f"Running Watershed segmentation on: {args.image}")
    print(f"  Strategy: {args.strategy}")
    print(f"  Smoothing: {smooth_flag}")
    
    segmented, _ = watershed_segmentation(
        img_gray=img_gray,
        gt_binary=gt_binary,
        strategy=args.strategy,
        smooth=smooth_flag
    )
    
    # 5. Save output
    cv2.imwrite(args.output, segmented)
    print(f"Success! Segmented binary mask saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
