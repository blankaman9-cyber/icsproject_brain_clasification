import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import config

class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        alpha_t = self.alpha.gather(0, targets)
        loss = -alpha_t * (1.0 - pt) ** self.gamma * log_pt
        return loss.mean()


def build_loss(class_weights: torch.Tensor) -> FocalLoss:
    criterion = FocalLoss(alpha=class_weights, gamma=config.FOCAL_GAMMA).to(config.DEVICE)
    print(f"  Loss: FocalLoss(gamma={config.FOCAL_GAMMA})")
    return criterion
