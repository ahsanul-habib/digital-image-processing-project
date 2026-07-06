import os
import cv2
import numpy as np
import argparse
import torch
from ultralytics import YOLO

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
    parser = argparse.ArgumentParser(description="Inference script to run YOLOv8 segmentation on any image.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to the input image file (grayscale or BGR)")
    parser.add_argument("--output", type=str, default="output_segmentation.png",
                        help="Path to save the output segmented binary mask (default: output_segmentation.png)")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to YOLOv8 weights best.pt (default: auto-detect best checkpoint)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on (cuda/cpu, default: auto-detect)")
    return parser.parse_args()

def main():
    args = parse_args()
    workspace_root = find_workspace_root()
    
    # 1. Validate image path
    if not os.path.exists(args.image):
        print(f"Error: Input image file '{args.image}' does not exist.")
        return
        
    # 2. Resolve weights path
    checkpoint_path = args.weights
    if checkpoint_path is None:
        # Search for the best.pt checkpoint in multiple possible locations
        possible_paths = [
            os.path.join(workspace_root, "Models", "NN", "yolo", "runs", "train", "weights", "best.pt"),
            os.path.join(workspace_root, "Models", "NN", "yolo", "runs", "segment", "train", "weights", "best.pt"),
            os.path.join(workspace_root, "Models", "NN", "yolo", "runs", "segment", "Models", "NN", "yolo", "runs", "train", "weights", "best.pt")
        ]
        for p in possible_paths:
            if os.path.exists(p):
                checkpoint_path = p
                break
                
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print(f"Error: YOLOv8 model weights 'best.pt' not found. Please specify the path using --weights.")
        return
        
    print(f"Loading YOLOv8 segmentation weights from: {checkpoint_path}")
    model = YOLO(checkpoint_path)
    
    # 3. Read image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: Could not read image from '{args.image}'")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 4. Predict
    print(f"Running inference on device: {args.device}...")
    results = model.predict(args.image, imgsz=256, device=args.device, verbose=False)
    res = results[0]
    
    # 5. Reconstruct the predicted mask
    if res.masks is not None:
        # Take the logical union of all predicted object masks (values > 0.5)
        pred_mask_torch = torch.any(res.masks.data > 0.5, dim=0)
        pred_binary = pred_mask_torch.cpu().numpy().astype(np.uint8)
        
        # Resize back to the original image dimensions if necessary
        if pred_binary.shape != img_gray.shape:
            pred_binary = cv2.resize(pred_binary, (img_gray.shape[1], img_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            
        # Convert to 0/255 range for visual mask storage
        segmented = pred_binary * 255
    else:
        # If no objects are detected, output is a black mask
        print("No oil spill detected in the input image. Saving empty mask.")
        segmented = np.zeros(img_gray.shape, dtype=np.uint8)
        
    # 6. Save output mask
    cv2.imwrite(args.output, segmented)
    print(f"Success! Segmented binary mask saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
