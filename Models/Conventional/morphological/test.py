import os
import cv2
import numpy as np
import argparse
from morphological import canny_morphological_segmentation

def parse_args():
    parser = argparse.ArgumentParser(description="Test Canny Morphological Segmentation on any image path.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to the input image file (grayscale or BGR)")
    parser.add_argument("--output", type=str, default="output_segmentation.png",
                        help="Path to save the output segmented binary mask (default: output_segmentation.png)")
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
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Validate paths
    if not os.path.exists(args.image):
        print(f"Error: Input image file '{args.image}' does not exist.")
        return
        
    # 2. Read input image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: Could not read image from '{args.image}'")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 3. Run segmentation
    smooth_flag = args.smooth.lower() == "true"
    print(f"Running Canny Morphological Segmentation on: {args.image}")
    print(f"  Smoothing: {smooth_flag}")
    print(f"  Canny Thresholds: ({args.canny_min}, {args.canny_max})")
    print(f"  Closing Kernel: {args.close_kernel}x{args.close_kernel} (Iters: {args.close_iters})")
    print(f"  Min Area Filter: {args.min_area} px")
    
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
    
    # 4. Save output
    cv2.imwrite(args.output, segmented)
    print(f"Success! Segmented binary mask saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
