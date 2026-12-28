import sys
from pathlib import Path
root = Path(__file__).parent.parent
current_dir = Path(__file__).parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

import os
import torch
from loss import CellTypeLoss, training_fold_weights
from evaluate import sklearn_metrics
from config import *
import time
import psutil
import os

class Trainer:
    """
    MSNet Trainer
    Pipeline: Train-->Validation-->Save Best Model-->Early Stopping
    """
    def __init__(self, model, graph, optimizer, device=DEVICE, save_path=SAVE_PATH):
        self.model = model.to(device)
        self.graph = graph
        self.device = device
        self.optimizer = optimizer
        self.save_path = save_path
        # Loss
        # Graph
        self.g1 = graph.g1.to(device)
        # Data
        self.feature = graph.node_feature.to(device)
        self.labels = graph.labels.to(device)
        self.train_mask = graph.train_mask.to(device)
        self.val_mask = graph.val_mask.to(device)
        self.test_mask = graph.test_mask.to(device)
        self.class_weights = training_fold_weights(self.labels, self.train_mask, graph.n_classes)
        self.criterion = CellTypeLoss(self.class_weights)
        # Best Metrics
        self.best_epoch = 0
        self.patience_counter = 0
        self.best_val_acc = 0.0
        self.best_val_macro_f1 = float("-inf")
        self.best_val_weighted_f1 = 0.0
        self.final_test_metrics = None

    def train_epoch(self):
        self.model.train()
        output = self.model(self.graph)
        logits = output["logits"]

        # Loss
        loss = self.criterion( output, self.labels, self.train_mask)
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_( self.model.parameters(), max_norm=5.0)
        self.optimizer.step()
        with torch.no_grad():
            pred = logits[self.train_mask].argmax(dim=1)
            true = self.labels[self.train_mask]
            metrics = sklearn_metrics(pred, true)

        return loss.item(), metrics

    @torch.no_grad()
    def validate_val(self):
        self.model.eval()
        output = self.model(self.graph)
        logits = output["logits"]
        pred = logits[self.val_mask].argmax(dim=1)
        true = self.labels[self.val_mask]
        metrics = sklearn_metrics(pred, true)

        return metrics

    @torch.no_grad()
    def evaluate_test(self):
        """TEST SET: final evaluation only, never used for model selection"""
        self.model.eval()
        output = self.model(self.graph)
        logits = output["logits"]
        pred = logits[self.test_mask].argmax(dim=1)
        true = self.labels[self.test_mask]
        metrics = sklearn_metrics(pred, true)

        return metrics

    # @torch.no_grad()
    # def predict_test_set(self):
    #     self.model.eval()
    #     output = self.model(self.graph)
    #     logits = output["logits"]
    #     y_pred = logits[self.test_mask].argmax(dim=1).cpu().numpy
    #     y_true = self.labels[self.test_mask].cpu().numpy()
    #     test_cell_indices = torch.where(self.test_mask)[0].cpu().numpy()

    #     return test_cell_indices,y_true,y_pred

    def save_checkpoint(self, epoch, val_metric):
        if val_metric["macro_f1"] > self.best_val_macro_f1:
            self.best_epoch = epoch
            self.best_val_acc = val_metric["acc"]
            self.best_val_macro_f1 = val_metric["macro_f1"]
            self.best_val_weighted_f1 = val_metric["weighted_f1"]
            torch.save(self.model.state_dict(),self.save_path)
            return True

        return False

    def load_checkpoint(self):
        if os.path.exists(self.save_path):
            self.model.load_state_dict(
                torch.load(self.save_path,map_location=self.device,weights_only=True))
            print("Checkpoint Loaded.")
        else:
            print("Checkpoint Not Found.")

    def fit(self, epochs=EPOCHS):
        print("Start Training SAMNet")
        total_start_time = time.time()
        for epoch in range(epochs):
            epoch_start = time.time()
            process = psutil.Process(os.getpid())
            cpu_mem = process.memory_info().rss / 1024 / 1024 / 1024  # GB
            loss, train_metric = self.train_epoch()
            val_metric = self.validate_val()
            is_best = self.save_checkpoint(epoch, val_metric)
            epoch_time = time.time() - epoch_start
            # test_metric = self.validate()
            print(f"Epoch {epoch:03d} | Loss {loss:.4f} | Train Acc {train_metric['acc']:.4f} | Train MF1 {train_metric['macro_f1']:.4f} | Train WF1 {train_metric['weighted_f1']:.4f} | Val Acc {val_metric['acc']:.4f} | Val MF1 {val_metric['macro_f1']:.4f} | Val WF1 {val_metric['weighted_f1']:.4f} | Time {epoch_time:.2f}s | CPU Mem {cpu_mem:.2f} GB" + ("  <-- Best" if is_best else ""))
            if EARLY_STOPPING:
                if is_best:
                    self.patience_counter = 0  # reset the counter
                else:
                    self.patience_counter += 1
                if self.patience_counter >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
                    break
        total_time = time.time() - total_start_time
        print(f"Total Training Time: {total_time/60:.2f} min")
        print("Training Finished")

        self.load_checkpoint()
        self.final_test_metrics = self.evaluate_test()

        print(f"Best Epoch        : {self.best_epoch}")
        print(f"Best Accuracy     : {self.best_val_acc:.4f}")
        print(f"Best Macro F1     : {self.best_val_macro_f1:.4f}")
        print(f"Best Weighted F1  : {self.best_val_weighted_f1:.4f}")

        print("\n====== FINAL UNBIASED TEST SET PERFORMANCE (report in paper) ======")
        tm = self.final_test_metrics
        print(f"Test Acc      : {tm['acc']:.4f}")
        print(f"Test Macro F1 : {tm['macro_f1']:.4f}")
        print(f"Test Weighted F1 : {tm['weighted_f1']:.4f}")
