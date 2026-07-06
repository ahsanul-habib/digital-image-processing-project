import os
import argparse
import shutil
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

def create_subset_dataset(workspace_root, num_train, num_val):
    """
    Creates a temporary subset dataset directory structure and returns the path to its YAML file.
    This enables fast verification runs without waiting for 6400+ images on CPU.
    """
    subset_dir = os.path.join(workspace_root, "Dataset", "yolo_subset")
    os.makedirs(os.path.join(subset_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(subset_dir, "images", "val"), exist_ok=True)
    os.makedirs(os.path.join(subset_dir, "labels", "train"), exist_ok=True)
    os.makedirs(os.path.join(subset_dir, "labels", "val"), exist_ok=True)
    
    # Original paths
    orig_img_train = os.path.join(workspace_root, "Dataset", "images", "train")
    orig_lbl_train = os.path.join(workspace_root, "Dataset", "labels", "train")
    orig_img_val = os.path.join(workspace_root, "Dataset", "images", "val")
    orig_lbl_val = os.path.join(workspace_root, "Dataset", "labels", "val")
    
    # Copy train files
    train_files = sorted(os.listdir(orig_img_train))[:num_train]
    for name in train_files:
        shutil.copy2(os.path.join(orig_img_train, name), os.path.join(subset_dir, "images", "train", name))
        lbl_name = os.path.splitext(name)[0] + ".txt"
        shutil.copy2(os.path.join(orig_lbl_train, lbl_name), os.path.join(subset_dir, "labels", "train", lbl_name))
        
    # Copy val files
    val_files = sorted(os.listdir(orig_img_val))[:num_val]
    for name in val_files:
        shutil.copy2(os.path.join(orig_img_val, name), os.path.join(subset_dir, "images", "val", name))
        lbl_name = os.path.splitext(name)[0] + ".txt"
        shutil.copy2(os.path.join(orig_lbl_val, lbl_name), os.path.join(subset_dir, "labels", "val", lbl_name))
        
    # Write subset YAML
    subset_yaml_path = os.path.join(workspace_root, "Dataset", "yolo_subset.yaml")
    subset_path_abs = subset_dir.replace("\\", "/")
    
    yaml_content = f"""# YOLOv8 Oil Spill Segmentation Subset Config
path: {subset_path_abs}
train: images/train
val: images/val
nc: 1
names:
  0: oil_spill
"""
    with open(subset_yaml_path, "w") as f:
        f.write(yaml_content)
        
    print(f"Created subset dataset (Train: {len(train_files)}, Val: {len(val_files)}) at: {subset_dir}")
    return subset_yaml_path

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Segmentation Model on Oil Spill Dataset")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of epochs to train (default: 5)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size for training (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate (default: 0.001)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to train on (cuda/cpu, default: auto-detect)")
    parser.add_argument("--num-images", type=str, default="all",
                        help="Limit train dataset size for quick runs (e.g. 100, or 'all', default: all)")
    return parser.parse_args()

def main():
    args = parse_args()
    workspace_root = find_workspace_root()
    
    # Check if labels are generated
    train_lbl_dir = os.path.join(workspace_root, "Dataset", "labels", "train")
    if not os.path.exists(train_lbl_dir) or len(os.listdir(train_lbl_dir)) == 0:
        print("YOLO labels not found. Running prepare_yolo_data.py first...")
        os.system(f'"{os.path.join(workspace_root, "myvenv", "Scripts", "python.exe")}" "{os.path.join(workspace_root, "Models", "NN", "yolo", "prepare_yolo_data.py")}"')
        
    # Resolve YAML configuration path
    if args.num_images != "all":
        try:
            num = int(args.num_images)
            num_val = max(10, num // 5)
            data_yaml = create_subset_dataset(workspace_root, num, num_val)
        except ValueError:
            data_yaml = os.path.join(workspace_root, "Dataset", "yolo_data.yaml")
    else:
        data_yaml = os.path.join(workspace_root, "Dataset", "yolo_data.yaml")
        
    # Load pretrained YOLOv8n-seg model
    # It will automatically download the checkpoint 'yolov8n-seg.pt' from Ultralytics if missing
    print("Loading pre-trained YOLOv8n-seg weights...")
    model = YOLO("yolov8n-seg.pt")
    
    # Train
    print(f"Starting training on device: {args.device} for {args.epochs} epochs...")
    project_dir = os.path.join(workspace_root, "Models", "NN", "yolo", "runs")
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=256,
        batch=args.batch_size,
        lr0=args.lr,
        device=args.device,
        workers=0, # Windows multiprocessing stability
        project=project_dir,
        name="train",
        exist_ok=True
    )
    print("\nTraining completed successfully.")

if __name__ == "__main__":
    main()
