import os
import json
import random
from typing import List, Tuple, Optional, Union
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class CWFIDDataset(Dataset):
    """
    Dataset loader for Crop/Weed Field Image Dataset (CWFID, 2015).
    Uses the quantile-L1 distribution-balanced stratified split (45 train / 6 val / 9 test)
    defined in datasets/splits/split_stratified.json.

    Classes:
      0: Background / Soil
      1: Crop (Carrot)
      2: Weed
    """
    def __init__(
        self,
        root_dir: str,
        target_size: Tuple[int, int] = (512, 512),
        split: str = 'test',
        split_file: str = 'split_stratified.json',
        custom_indices: Optional[List[int]] = None,
        is_train: bool = False
    ):
        self.root_dir = root_dir
        self.target_size = target_size
        self.is_train = is_train

        self.img_dir = os.path.join(root_dir, 'images')
        self.mask_dir = os.path.join(root_dir, 'annotations')

        # Load split indices
        if custom_indices is not None:
            self.indices = custom_indices
        else:
            split_path = os.path.join(os.path.dirname(__file__), 'splits', split_file)
            if not os.path.exists(split_path):
                # Fallback exact quantile-L1 stratified 45 / 6 / 9 split (Table S2)
                if split == 'train':
                    self.indices = [1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 22, 23, 24, 26, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 54, 55, 56, 60]
                elif split == 'val':
                    self.indices = [11, 14, 19, 27, 31, 59]
                else:
                    self.indices = [4, 13, 18, 21, 25, 50, 53, 57, 58]
            else:
                with open(split_path, 'r') as f:
                    data = json.load(f)
                split_dict = data['split'] if 'split' in data else data
                self.indices = split_dict[split]

        # Match files by index
        self.image_files = []
        if os.path.exists(self.img_dir):
            all_files = sorted(os.listdir(self.img_dir))
            for idx in self.indices:
                prefix = f"{idx:03d}_"
                matched = False
                for f in all_files:
                    if f.startswith(prefix) and f.endswith('_image.png'):
                        self.image_files.append(f)
                        matched = True
                        break
                if not matched:
                    # Direct standard naming fallback
                    self.image_files.append(f"{idx:03d}_image.png")
        else:
            self.image_files = [f"{idx:03d}_image.png" for idx in self.indices]

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_name = img_name.replace('_image.png', '_annotation.png')
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert('RGB')
        mask_rgb = np.array(Image.open(mask_path).convert('RGB'))

        # Map RGB annotation to semantic class indices
        # Red channel > 128 -> Weed (2); Green channel > 128 -> Crop (1)
        mask_mapped = np.zeros((mask_rgb.shape[0], mask_rgb.shape[1]), dtype=np.int64)
        mask_mapped[mask_rgb[:, :, 1] > 128] = 1
        mask_mapped[mask_rgb[:, :, 0] > 128] = 2

        image_tensor = TF.to_tensor(image) # (3, H, W) in [0, 1]
        mask_tensor = torch.from_numpy(mask_mapped).long().unsqueeze(0) # (1, H, W)

        # Resize to target resolution
        image_tensor = TF.resize(image_tensor, self.target_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask_tensor = TF.resize(mask_tensor, self.target_size, interpolation=TF.InterpolationMode.NEAREST).squeeze(0)

        # Data augmentation for training
        if self.is_train:
            if random.random() > 0.5:
                image_tensor = TF.hflip(image_tensor)
                mask_tensor = TF.hflip(mask_tensor)
            if random.random() > 0.5:
                kernel_size = random.choice([3, 5])
                sigma = random.uniform(0.1, 2.0)
                image_tensor = TF.gaussian_blur(image_tensor, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])

        # Normalize with ImageNet statistics
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        image_tensor = TF.normalize(image_tensor, mean=mean, std=std)

        return image_tensor, mask_tensor
