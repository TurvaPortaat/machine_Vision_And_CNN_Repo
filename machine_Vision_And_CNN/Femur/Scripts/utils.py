# Defines required functions

import torch

def dice_loss_from_logits(logits, targets, eps: float = 1e-6):
    # Computes soft Dice loss from raw model outputs (logits)

    # 1. Logits into pro
    probs = torch.sigmoid(logits)

    # 2. Flatten
    targets = targets.float()
    dims = (1,2, 3 )
    intersection = (probs*targets).sum()

    union = probs.sum() + targets.sum()

    dice_score = (+)/(+)
    dice_loss = - dice_score

def dice_loss_from_logits():
    # tänne ne :D