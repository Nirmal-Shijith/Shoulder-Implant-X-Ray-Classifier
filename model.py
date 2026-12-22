import os
import random

import numpy as np
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3

CLASS_NAMES = [
    "Accumed Polarus",
    "Arthex Inverse",
    "Arthex universe",
    "Biomet Bio-Angular",
    "Biomet Comprehensive",
    "Biomet verso",
    "DJO Encore Reverse",
    "DePuy Global Advantage CTA Head",
    "Depuy Delta",
    "Depuy Global",
    "EXATECH Equinox",
    "Evolutis UNIC",
    "Exatech Interspace",
    "Stryker O leary",
    "Stryker solar",
    "Tornier Aequalis Modular",
    "Tornier Press Fit",
    "Zimmer Bigliani",
    "Zimmer Biomet Sidus",
    "Zimmer Fenlin total shoulder system",
    "simth and nephew promos",
]

MODEL_PATH = "efficientnet_b3_best_model.pth"
IMAGE_SIZE = 300
DEFAULT_EXCLUDED_CLASS = "TORNIER Simpliciti"

inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_model(num_classes: int, pretrained: bool = False, dropout: float = 0.4) -> nn.Module:
    weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
    model = efficientnet_b3(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def preprocess_image(image: Image.Image):
    return inference_transform(image).unsqueeze(0)


class ShoulderImplantDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        transform=None,
        min_images_per_class: int = 10,
        max_images_per_class: int = 15,
        excluded_class: str = DEFAULT_EXCLUDED_CLASS,
    ):
        self.image_paths = []
        self.labels = []
        self.classes = []
        self.transform = transform

        for class_name in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_path) or class_name == excluded_class:
                continue
            images = [
                img for img in os.listdir(class_path)
                if img.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if len(images) < min_images_per_class:
                continue
            self.classes.append(class_name)
            selected = random.sample(images, min(len(images), max_images_per_class))
            for img in selected:
                self.image_paths.append(os.path.join(class_path, img))
                self.labels.append(class_name)

        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(sorted(self.classes))}
        self.labels = [self.class_to_idx[label] for label in self.labels]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label
