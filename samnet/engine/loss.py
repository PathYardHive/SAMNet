import torch
import torch.nn as nn

def training_fold_weights(labels, train_mask, n_classes):
    """Return N_train / (C * n_train,c) from the current training mask."""
    if labels.ndim != 1 or train_mask.shape != labels.shape:
        raise ValueError("Expected an aligned one-dimensional label vector and training mask")
    train = labels[train_mask.bool()].long()
    if train.numel() == 0:
        raise ValueError("The training fold is empty")
    if n_classes < 1 or (train < 0).any() or (train >= n_classes).any():
        raise ValueError("Training labels must fall within the declared class vocabulary")
    counts = torch.bincount(train, minlength=n_classes)
    absent = torch.where(counts == 0)[0]
    if absent.numel():
        raise ValueError(f"Training fold lacks classes {absent.tolist()}")
    return (train.numel() / (n_classes * counts.double())).float()


class CellTypeLoss(nn.Module):
    """Class-weighted cross entropy (computed only on training-mask cells under the block split)"""

    def __init__(self, class_weights=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, output, labels, mask):
        logits = output["logits"]
        mask = mask.bool()
        return self.ce(logits[mask], labels[mask])
