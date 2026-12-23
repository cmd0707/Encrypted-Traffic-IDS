import torch
from torch import nn
from torch.nn import functional as F


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        if not 0 <= alpha <= 1 or gamma < 0:
            raise ValueError('alpha must be in [0, 1] and gamma must be nonnegative.')
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probability_correct = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - probability_correct).pow(self.gamma) * bce).mean()


def make_loss(name, positive_weight, gamma=2.0):
    if name == 'bce':
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(positive_weight)))
    if name == 'focal':
        return BinaryFocalLoss(alpha=positive_weight / (1 + positive_weight), gamma=gamma)
    raise ValueError(f'Unknown loss: {name}')
