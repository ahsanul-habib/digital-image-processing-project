import os
import cv2
import numpy as np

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

def convert_masks_to_yolo_labels(mask_dir, label_dir):
    """
    Converts binary masks into YOLOv8 segmentation polygon label files.
    """
    if not os.path.exists(mask_dir):
        print(f"Error: Mask directory '{mask_dir}' not found.")
        return
        
    os.makedirs(label_dir, exist_ok=True)
    mask_files = sorted(os.listdir(mask_dir))
    total = len(mask_files)
    print(f"Converting {total} masks from '{mask_dir}' to YOLO labels in '{label_dir}'...")
    
    converted_count = 0
    for i, name in enumerate(mask_files):
        mask_path = os.path.join(mask_dir, name)
        # YOLO labels have the same basename but .txt extension
        label_name = os.path.splitext(name)[0] + ".txt"
        label_path = os.path.join(label_dir, label_name)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Warning: Could not read mask '{mask_path}'")
            continue
            
        h, w = mask.shape
        # Threshold just in case
        binary_mask = (mask > 0).astype(np.uint8)
        
        # Find external contours
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        polygons = []
        for contour in contours:
            # Flatten contour coordinates
            pts = contour.squeeze(1) # (N, 2)
            if len(pts.shape) < 2 or len(pts) < 3:
                # Contours must have at least 3 points to form a polygon
                continue
                
            # Normalize and format coordinates
            normalized_pts = []
            for x, y in pts:
                normalized_pts.append(f"{x / w:.6f}")
                normalized_pts.append(f"{y / h:.6f}")
                
            # YOLO format: Class ID is 0 for 'oil_spill'
            polygons.append(f"0 {' '.join(normalized_pts)}")
            
        # Write to txt file (even empty file if no contours found, representing background-only image)
        with open(label_path, "w") as f:
            f.write("\n".join(polygons))
            
        converted_count += 1
        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"  Converted {i + 1}/{total} masks...")
            
    print(f"Successfully created {converted_count} label files.")

def main():
    workspace_root = find_workspace_root()
    print(f"Workspace Root resolved to: {workspace_root}")
    
    # Paths
    train_mask_dir = os.path.join(workspace_root, "Dataset", "masks", "train")
    val_mask_dir = os.path.join(workspace_root, "Dataset", "masks", "val")
    train_label_dir = os.path.join(workspace_root, "Dataset", "labels", "train")
    val_label_dir = os.path.join(workspace_root, "Dataset", "labels", "val")
    yolo_yaml_path = os.path.join(workspace_root, "Dataset", "yolo_data.yaml")
    
    # Perform conversion
    convert_masks_to_yolo_labels(train_mask_dir, train_label_dir)
    convert_masks_to_yolo_labels(val_mask_dir, val_label_dir)
    
    # Generate yolo_data.yaml
    # Use forward slashes for cross-platform compatibility in Ultralytics config
    dataset_path_abs = workspace_root.replace("\\", "/")
    
    yaml_content = f"""# YOLOv8 Oil Spill Segmentation Dataset Config
path: {dataset_path_abs}/Dataset
train: images/train
val: images/val
nc: 1
names:
  0: oil_spill
"""
    with open(yolo_yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\nGenerated YOLOv8 dataset YAML configuration at: {yolo_yaml_path}")

if __name__ == "__main__":
    main()
