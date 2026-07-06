import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import OilSpillDataset
from model import UNet
from tqdm import tqdm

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
    parser = argparse.ArgumentParser(description="Train U-Net Segmentation Model on Oil Spill Dataset")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of epochs to train (default: 5)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size for training (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to train on (cuda/cpu, default: auto-detect)")
    parser.add_argument("--init-features", type=int, default=16,
                        help="Base feature channels of UNet (default: 16 for lightweight CPU/GPU execution)")
    parser.add_argument("--num-images", type=str, default="all",
                        help="Limit train dataset size for quick runs (e.g. 200, or 'all', default: all)")
    parser.add_argument("--resume", type=str, default="True",
                        help="Resume training from the best checkpoint if it exists (True/False, default: True)")
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"Training on device: {device}")
    
    # Paths
    workspace_root = find_workspace_root()
    train_img_dir = os.path.join(workspace_root, "Dataset", "images", "train")
    train_mask_dir = os.path.join(workspace_root, "Dataset", "masks", "train")
    val_img_dir = os.path.join(workspace_root, "Dataset", "images", "val")
    val_mask_dir = os.path.join(workspace_root, "Dataset", "masks", "val")
    checkpoint_dir = os.path.join(workspace_root, "Models", "NN", "unet", "checkpoints")
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Get file lists
    train_files = sorted(os.listdir(train_img_dir))
    val_files = sorted(os.listdir(val_img_dir))
    
    # Limit number of images for quick training if requested
    if args.num_images != "all":
        try:
            num = int(args.num_images)
            train_files = train_files[:num]
            # Limit val to 20% of train size
            val_files = val_files[:max(10, num // 5)]
            print(f"Limiting dataset to {len(train_files)} train images and {len(val_files)} val images.")
        except ValueError:
            pass
            
    # Datasets and loaders
    train_dataset = OilSpillDataset(train_img_dir, train_mask_dir, train_files, augment=True)
    val_dataset = OilSpillDataset(val_img_dir, val_mask_dir, val_files, augment=False)
    
    # num_workers is set to 0 for Windows stability with PyTorch loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Model
    model = UNet(in_channels=1, out_channels=1, init_features=args.init_features)
    model = model.to(device)
    
    # Loss and Optimizer
    # BCEWithLogitsLoss combines Sigmoid + BCE loss for numerical stability
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Checkpoint Resume Logic
    resume_flag = args.resume.lower() == "true"
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
    start_epoch = 1
    best_val_loss = float('inf')
    
    if resume_flag and os.path.exists(checkpoint_path):
        print(f"Loading existing checkpoint from {checkpoint_path} to resume training...")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_loss = checkpoint.get('val_loss', float('inf'))
            print(f"Resumed from Epoch {start_epoch} (Previous Best Val Loss: {best_val_loss:.4f})")
        except Exception as e:
            print(f"Warning: Failed to load checkpoint. Starting from scratch. Error: {e}")
            start_epoch = 1
            best_val_loss = float('inf')
    else:
        print("Starting training from scratch.")
        
    print(f"Dataset Size: Train = {len(train_dataset)}, Validation = {len(val_dataset)}")
    end_epoch = start_epoch + args.epochs - 1
    print(f"Training U-Net for {args.epochs} additional epochs (Epoch {start_epoch} to {end_epoch})...")
    
    for epoch in range(start_epoch, start_epoch + args.epochs):
        # Training Phase
        model.train()
        train_loss = 0.0
        
        # tqdm progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{end_epoch} [Train]")
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Backward pass & Optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            pbar.set_postfix(batch_loss=loss.item())
            
        train_loss = train_loss / len(train_dataset)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
        val_loss = val_loss / len(val_dataset)
        
        print(f"Epoch {epoch}/{end_epoch} Summary: Train Loss = {train_loss:.4f} | Val Loss = {val_loss:.4f}")
        
        # Save checkpoint if it's the best so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'init_features': args.init_features
            }, checkpoint_path)
            print(f"  --> Saved new best model checkpoint to {checkpoint_path} (Val Loss: {val_loss:.4f})")
            
    print("\nTraining completed successfully.")

if __name__ == "__main__":
    main()
