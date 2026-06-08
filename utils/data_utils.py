import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from collections import Counter
import config


def get_dataloaders():
    train_tf = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])

    full_train = datasets.ImageFolder(config.TRAIN_DIR, transform=train_tf)
    full_val   = datasets.ImageFolder(config.TRAIN_DIR, transform=val_tf)
    test_ds    = datasets.ImageFolder(config.TEST_DIR,  transform=val_tf)

    targets = [label for _, label in full_train.samples]
    train_idx, val_idx = train_test_split(
        range(len(full_train)),
        test_size=config.VAL_SPLIT,
        stratify=targets,
        random_state=config.RANDOM_SEED
    )

    train_ds = Subset(full_train, train_idx)
    val_ds   = Subset(full_val,   val_idx)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False,
                              num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False,
                              num_workers=config.NUM_WORKERS, pin_memory=True)

    train_targets  = [targets[i] for i in train_idx]
    class_counts   = Counter(train_targets)
    total          = len(train_targets)
    class_weights  = torch.tensor([
        total / (config.NUM_CLASSES * class_counts[c])
        for c in range(config.NUM_CLASSES)
    ], dtype=torch.float32).to(config.DEVICE)

    print(f"\n{'='*45}")
    print(f"  Train : {len(train_ds)} | Val : {len(val_ds)} | Test : {len(test_ds)}")
    print(f"  Class weights: {[round(w.item(),3) for w in class_weights]}")
    print(f"{'='*45}\n")

    return train_loader, val_loader, test_loader, class_weights
