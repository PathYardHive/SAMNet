import torch
import torch.nn as nn

class CellTypeLoss(nn.Module):
    """Class-weighted cross entropy (computed only on training-mask cells under the block split)"""

    def __init__(self, class_weights=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, output, labels, mask):
        logits = output["logits"]
        mask = mask.bool()
        return self.ce(logits[mask], labels[mask])
