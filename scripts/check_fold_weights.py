"""Regression check for the masked-label frequency issue in the weighted loss."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samnet"))
from engine.trainer import Trainer
from engine.loss import training_fold_weights


def evaluate(labels):
    mask = torch.tensor([True] * 4 + [False] * 4)
    graph = SimpleNamespace(g1=torch.empty(0), node_feature=torch.zeros(8, 2),
                             labels=labels, n_classes=2, train_mask=mask,
                             val_mask=torch.zeros_like(mask), test_mask=~mask)
    model = torch.nn.Linear(2, 2)
    trainer = Trainer(model, graph, torch.optim.AdamW(model.parameters()), device=torch.device("cpu"))
    logits = torch.zeros((8, 2), requires_grad=True)
    loss = trainer.criterion({"logits": logits}, labels, mask)
    loss.backward()
    return trainer.class_weights, loss.detach(), logits.grad


def main():
    a = torch.tensor([0, 0, 0, 1, 0, 0, 0, 1])
    b = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
    lhs, rhs = evaluate(a), evaluate(b)
    for x, y in zip(lhs, rhs):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    torch.testing.assert_close(lhs[0], torch.tensor([2 / 3, 2.0]))
    torch.testing.assert_close(lhs[2][3, 1], torch.tensor(-0.25))
    torch.testing.assert_close(lhs[2][4:], torch.zeros(4, 2))
    torch.testing.assert_close(training_fold_weights(a, torch.tensor([1, 0, 0, 1, 0, 0, 0, 0]), 2), torch.ones(2))
    try:
        training_fold_weights(a, torch.tensor([1, 1, 1, 0, 0, 0, 0, 0]), 2)
    except ValueError as exc:
        if "lacks classes" not in str(exc):
            raise
    else:
        raise AssertionError("The missing training class should be reported")
    print("Held-out frequencies changed. Weights, loss and training gradients agree exactly.")
    print("Selected true-class logit gradient: -0.250000 in both conditions.")


if __name__ == "__main__":
    main()
