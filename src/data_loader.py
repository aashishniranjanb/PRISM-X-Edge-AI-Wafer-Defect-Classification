import os
import cv2
import torch
from torch.utils.data import Dataset
from .augmentations import get_transforms

class WaferDataset(Dataset):
    def __init__(self, root_dir, class_to_idx, train=True):
        self.root_dir = root_dir
        self.samples = []
        self.class_to_idx = class_to_idx
        self.transform = get_transforms(train)

        for class_name in os.listdir(root_dir):
            class_path = os.path.join(root_dir, class_name)
            for img in os.listdir(class_path):
                self.samples.append((os.path.join(class_path, img),
                                     class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = image.astype("float32") / 255.0
        image = self.transform(image=image)["image"]
        return image, label
