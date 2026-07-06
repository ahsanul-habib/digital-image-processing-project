import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class OilSpillDataset(Dataset):
    """
    PyTorch Dataset for Oil Spill Segmentation.
    Loads grayscale images and binary masks on-the-fly, normalizes them, 
    and applies simple tensor-based augmentations.
    """
    def __init__(self, img_dir, mask_dir, img_files, augment=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_files = img_files
        self.augment = augment

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)
        
        # Read image in grayscale
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Read mask
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            raise FileNotFoundError(f"Mask not found: {mask_path}")
            
        # Normalize image to [0.0, 1.0]
        img_normalized = img_gray.astype(np.float32) / 255.0
        
        # Ensure mask is strictly 0 and 1 binary format
        mask_binary = (gt_mask > 0).astype(np.float32)
        
        # Convert to float PyTorch tensors and add channel dimension (1, H, W)
        img_tensor = torch.tensor(img_normalized, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.tensor(mask_binary, dtype=torch.float32).unsqueeze(0)
        
        # Basic data augmentation during training to prevent overfitting
        if self.augment:
            # Horizontal flip
            if np.random.rand() < 0.5:
                img_tensor = torch.flip(img_tensor, dims=[2])
                mask_tensor = torch.flip(mask_tensor, dims=[2])
            # Vertical flip
            if np.random.rand() < 0.5:
                img_tensor = torch.flip(img_tensor, dims=[1])
                mask_tensor = torch.flip(mask_tensor, dims=[1])
                
        return img_tensor, mask_tensor
