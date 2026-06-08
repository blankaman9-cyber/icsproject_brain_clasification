import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import config


def build_model() -> nn.Module:
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features   
    model.classifier = nn.Sequential(
        nn.Dropout(p=config.DROPOUT_RATE),
        nn.Linear(in_features, config.NUM_CLASSES)
    )

    model = model.to(config.DEVICE)
    _summary(model)
    return model


def unfreeze_last_blocks(model: nn.Module) -> nn.Module:
    total = len(model.features)
    from_idx = total - config.UNFREEZE_BLOCKS

    for i, block in enumerate(model.features):
        if i >= from_idx:
            for param in block.parameters():
                param.requires_grad = True

    print(f"\n  Unfroze last {config.UNFREEZE_BLOCKS} blocks for fine-tuning")
    _summary(model)
    return model


def _summary(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Params — trainable: {trainable:,} / total: {total:,}")
