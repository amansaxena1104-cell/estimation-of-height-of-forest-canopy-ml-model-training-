import torch
from torch.utils.data import Dataset
import numpy as np
import os


class ForestDataset(Dataset):

    def __init__(self, image_dir, label_dir):

        self.image_dir = image_dir
        self.label_dir = label_dir

        # ensure consistent ordering
        self.files = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        img_path = os.path.join(self.image_dir, self.files[idx])
        lbl_path = os.path.join(self.label_dir, self.files[idx])

        image = np.load(img_path).astype(np.float32) / 255.0
        label = np.load(lbl_path).astype(np.float32) / 40.0

        image = torch.from_numpy(image)
        label = torch.from_numpy(label)

        return image, label