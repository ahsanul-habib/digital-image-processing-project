import os
import cv2
import numpy as np
import argparse
from region_growing import region_growing, get_seed_point

def parse_args():
    parser = argparse.ArgumentParser(description="Test Region Growing Segmentation on any image path.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to the input image file (grayscale or BGR)")
    parser.add_argument("--output", type=str, default="output_segmentation.png",
                        help="Path to save the output segmented binary mask (default: output_segmentation.png)")
    parser.add_argument("--threshold", type=int, default=30,
                        help="Intensity threshold for region growing (default: 30)")
    parser.add_argument("--smooth", type=str, default="True",
                        help="Apply Gaussian smoothing filter before segmentation (True/False, default: True)")
    
    # Seed point options
    parser.add_argument("--seed-point", type=int, nargs=2, default=None, metavar=('ROW', 'COL'),
                        help="Manual starting coordinate (row col). If omitted, falls back to automated detection.")
    parser.add_argument("--mask", type=str, default=None,
                        help="Path to optional ground truth mask. If provided, enables mask-guided seed strategies.")
    parser.add_argument("--seed-strategy", type=str, default="distance_transform",
                        choices=["centroid", "distance_transform"],
                        help="Seed selection strategy when --mask is provided (default: distance_transform)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Validate paths
    if not os.path.exists(args.image):
        print(f"Error: Input image file '{args.image}' does not exist.")
        return
        
    if args.mask and not os.path.exists(args.mask):
        print(f"Error: Mask file '{args.mask}' does not exist.")
        return
        
    # 2. Read input image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: Could not read image from '{args.image}'")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 3. Preprocessing
    smooth_flag = args.smooth.lower() == "true"
    if smooth_flag:
        img_processed = cv2.GaussianBlur(img_gray, (5, 5), 0)
    else:
        img_processed = img_gray
        
    # 4. Resolve seed point
    h, w = img_gray.shape
    if args.seed_point is not None:
        seed_point = tuple(args.seed_point)
        print(f"Using manual seed point: {seed_point}")
    elif args.mask is not None:
        # Load mask and extract seed
        gt_mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            print(f"Error: Could not read mask from '{args.mask}'")
            return
        gt_binary = (gt_mask > 0).astype(np.uint8)
        seed_point = get_seed_point(gt_binary, strategy=args.seed_strategy)
        print(f"Using mask-guided seed point ({args.seed_strategy}): {seed_point}")
    else:
        # Automated seed: find darkest pixel in center 50% region of the image
        r_min, r_max = int(0.25 * h), int(0.75 * h)
        c_min, c_max = int(0.25 * w), int(0.75 * w)
        sub_img = img_processed[r_min:r_max, c_min:c_max]
        min_val = np.min(sub_img)
        min_coords = np.argwhere(sub_img == min_val)
        best_coord = min_coords[len(min_coords) // 2]  # center coordination for ties
        seed_point = (r_min + best_coord[0], c_min + best_coord[1])
        print(f"Using automated center-darkest seed point: {seed_point} (Intensity: {img_processed[seed_point]})")
        
    # Validate seed point boundaries
    if not (0 <= seed_point[0] < h and 0 <= seed_point[1] < w):
        print(f"Error: Resolved seed point {seed_point} is out of image bounds ({h}x{w}).")
        return
        
    # 5. Run region growing
    print(f"Running Region Growing segmentation on: {args.image}")
    print(f"  Threshold: {args.threshold}")
    
    segmented = region_growing(img_processed, seed_point, threshold=args.threshold)
    
    # 6. Save output mask
    cv2.imwrite(args.output, segmented)
    print(f"Success! Segmented binary mask saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
