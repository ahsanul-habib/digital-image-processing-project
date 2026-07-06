import os
import cv2
import numpy as np
import argparse
import torch
from model import UNet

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
    parser = argparse.ArgumentParser(description="Inference script to run U-Net segmentation on any image.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to the input image file (grayscale or BGR)")
    parser.add_argument("--output", type=str, default="output_segmentation.png",
                        help="Path to save the output segmented binary mask (default: output_segmentation.png)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to U-Net checkpoints best_model.pth (default: auto-detect best checkpoint)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on (cuda/cpu, default: auto-detect)")
    return parser.parse_args()

def main():
    args = parse_args()
    workspace_root = find_workspace_root()
    device = torch.device(args.device)
    
    # 1. Validate image path
    if not os.path.exists(args.image):
        print(f"Error: Input image file '{args.image}' does not exist.")
        return
        
    # 2. Resolve checkpoint path
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(workspace_root, "Models", "NN", "unet", "checkpoints", "best_model.pth")
        
    if not os.path.exists(checkpoint_path):
        print(f"Error: U-Net weights checkpoint file '{checkpoint_path}' not found.")
        return
        
    # 3. Load checkpoint and initialize model
    print(f"Loading U-Net weights from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    init_features = checkpoint.get('init_features', 16)
    
    model = UNet(in_channels=1, out_channels=1, init_features=init_features)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 4. Read and preprocess image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Error: Could not read image from '{args.image}'")
        return
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    orig_h, orig_w = img_gray.shape
    
    # Resize to the training resolution (256x256)
    img_resized = cv2.resize(img_gray, (256, 256), interpolation=cv2.INTER_LINEAR)
    
    # Normalization & shape mapping (1, 1, 256, 256)
    img_normalized = img_resized.astype(np.float32) / 255.0
    img_tensor = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    # 5. Predict
    print(f"Running inference on device: {device}...")
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)
        pred_prob = probs.squeeze().cpu().numpy()
        
    # 6. Binarize & save output
    # Threshold probabilities at 0.5
    pred_binary = (pred_prob > 0.5).astype(np.uint8)
    
    # Resize prediction back to original dimensions
    if pred_binary.shape != (orig_h, orig_w):
        pred_binary = cv2.resize(pred_binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
    segmented = pred_binary * 255
    
    cv2.imwrite(args.output, segmented)
    print(f"Success! Segmented binary mask saved to: {os.path.abspath(args.output)}")

if __name__ == "__main__":
    main()
