import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score # confusion_matrix, classification_report
from config import *

def fast_evaluate(logits, labels, mask):
    """
    High-performance version:
    - no numpy inside the training loop
    - tensor filtering only
    """
    if mask is None:
        mask = torch.ones_like(labels, dtype=torch.bool)
    if mask.device != logits.device:
        mask = mask.to(logits.device)
    logits = logits[mask]
    labels = labels[mask]
    pred = logits.argmax(dim=1)
    correct = (pred == labels).sum().item()
    total = labels.shape[0]
    acc = correct / total

    return {"acc": acc}

def sklearn_metrics(pred, true):
    pred = pred.cpu().numpy()
    true = true.cpu().numpy()

    return {
        "acc": accuracy_score(true, pred),
        "macro_f1": f1_score(true, pred, average="macro"),
        "weighted_f1": f1_score(true, pred, average="weighted")
    }

def print_evaluation_metrics(metrics, epoch=EPOCHS):
    if epoch % LOG_INTERVAL == 0:
        print(f"===== Epoch {epoch} Evaluation =====")
        print(f"Accuracy: {metrics['acc']:.4f}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
        # print(f"Total Samples: {metrics['num_samples']} | Correct: {metrics['num_correct']}")
