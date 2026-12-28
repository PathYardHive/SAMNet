# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from dgl.dataloading import DataLoader
from dgl.dataloading import MultiLayerNeighborSampler 
# self-defined
from utils import load_data_internal
from models import GNN
from pprint import pprint
import warnings
import dgl
from dgl.base import DGLWarning
# Suppress the DGL CPU affinity performance warning.
warnings.filterwarnings("ignore", category=DGLWarning, message="Dataloader CPU affinity opt is not enabled")


class Trainer:
    def __init__(self, params):
        self.params = params
        self.prj_path = Path(__file__).parent.resolve()
        # Keep the checkpoints under the species-specific model directory.
        self.save_path = Path(self.params.result_save_dir) / 'checkpoints'
        self.result_save_dir = Path(self.params.result_save_dir)
        self.result_save_dir.mkdir(parents=True, exist_ok=True)
        if not self.save_path.exists():
            self.save_path.mkdir(parents=True)
        # Use the CPU when the GPU index is -1.
        self.device = torch.device('cpu' if self.params.gpu == -1 else f'cuda:{params.gpu}')
        # Read the graph, split indices and class labels.
        self.num_cells, self.num_genes, self.num_labels, self.graph, self.train_ids, self.val_ids, self.test_ids, self.labels = load_data_internal(params)
        self.labels = self.labels.to(self.device)

        self.model = GNN(in_feats=self.params.dense_dim,
                         n_hidden=self.params.hidden_dim,
                         n_classes=self.num_labels,
                         n_layers=self.params.n_layers,
                         gene_num=self.num_genes,
                         activation=F.relu,
                         dropout=self.params.dropout).to(self.device)

        # Configure Adam with the requested learning rate and weight decay.
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params.lr,
                                          weight_decay=self.params.weight_decay)
        # Sum the cross-entropy loss over the batch.
        self.loss_fn = nn.CrossEntropyLoss(reduction='sum')
        # A zero fan-out selects all available neighbours.
        if self.params.num_neighbors == 0:
            self.num_neighbors = self.num_cells + self.num_genes
        else:
            self.num_neighbors = self.params.num_neighbors


        print(f"Train Number: {len(self.train_ids)}, Test Number: {len(self.test_ids)}")

    def fit(self):
        # Track the best validation checkpoint.
        best_val_macro_f1 = -1.0
        best_val_acc = 0.0
        best_val_weighted_f1 = 0.0
        best_epoch = 0
        patience_counter = 0

        for epoch in range(self.params.n_epochs):
            loss = self.train()

            # Training metrics are for monitoring only.
            train_correct, train_unsure, train_macro_f1, train_weighted_f1 = self.evaluate(self.train_ids, 'train')
            train_acc = train_correct / len(self.train_ids)

            # Validation Macro F1 determines checkpoint selection and early stopping.
            val_correct, val_unsure, val_macro_f1, val_weighted_f1 = self.evaluate(self.val_ids, 'val')
            val_acc = val_correct / len(self.val_ids)


            is_best = False
            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_val_acc = val_acc
                best_val_weighted_f1 = val_weighted_f1
                best_epoch = epoch
                patience_counter = 0
                is_best = True
                self.save_model()
            else:
                patience_counter +=1

            # Log the training and validation metrics during training.
            print(f">>>>Epoch {epoch:04d}: Train Acc {train_acc:.4f} | Train MF1 {train_macro_f1:.4f} | Train WF1 {train_weighted_f1:.4f} | Loss {loss / len(self.train_ids):.4f}")
            print(f"         Val  Acc {val_acc:.4f} | Val MF1 {val_macro_f1:.4f} | Val WF1 {val_weighted_f1:.4f} {'<<Best(Val)' if is_best else ''}")


            if self.params.early_stop and patience_counter >= self.params.patience:
                print(f"Early stopping trigger at epoch {epoch}, patience={self.params.patience}")
                break

            if train_acc == 1.0:
                break

        # Restore the selected checkpoint before evaluating the test partition.
        print("\n==== Load best checkpoint for final TEST evaluation ====")
        self.load_best_model()
        test_correct, test_unsure, test_macro_f1, test_weighted_f1 = self.evaluate(self.test_ids, 'test')
        test_acc = test_correct / len(self.test_ids)
        # Export test predictions for the paired comparisons.
        self.save_prediction_csv(self.test_ids)

        print("\n==== BEST VALIDATION METRICS (model selection basis) ====")
        print(f"Best Epoch: {best_epoch}")
        print(f"Val Acc {best_val_acc:.4f} | Val Macro-F1 {best_val_macro_f1:.4f} | Val Weighted-F1 {best_val_weighted_f1:.4f}")

        print("\n==== FINAL UNBIASED TEST SET RESULT (Report in paper) ====")
        print(f"Test Total {len(self.test_ids)}, Test Correct {test_correct}, Test Unsure {test_unsure}")
        print(f"Test Acc {test_acc:.4f} | Test Macro-F1 {test_macro_f1:.4f} | Test Weighted-F1 {test_weighted_f1:.4f}")


    def train(self):
        self.model.train()
        total_loss = 0.0

        # Sample neighbours for each GNN layer.
        sampler = MultiLayerNeighborSampler(
            [self.num_neighbors] * self.params.n_layers
        )

        # Load batches of training nodes from the graph.
        dataloader = DataLoader(
            self.graph,
            self.train_ids,
            sampler,
            batch_size=self.params.batch_size,
            shuffle=True,
            num_workers=self.params.num_workers,
            drop_last=False,
            device=self.device
        )


        for input_nodes, output_nodes, blocks in dataloader:

            blocks = [b.to(self.device) for b in blocks]

            logits = self.model(blocks)
            # Compute the loss for the destination nodes in the batch.
            loss = self.loss_fn(logits, self.labels[output_nodes])


            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss

    def evaluate(self, ids, type='test'):
        self.model.eval()
        total_correct = 0
        total_unsure = 0
        all_y_true = []
        all_y_pred = []

        # Use all neighbours for evaluation.
        sampler = MultiLayerNeighborSampler(
            [self.num_cells + self.num_genes] * self.params.n_layers
        )

        dataloader = DataLoader(
            self.graph,
            ids,
            sampler,
            batch_size=self.params.batch_size,
            shuffle=False,
            num_workers=self.params.num_workers,
            drop_last=False,
            device=self.device
        )

        with torch.no_grad():
            for input_nodes, output_nodes, blocks in dataloader:

                blocks = [b.to(self.device) for b in blocks]
                logits = self.model(blocks).cpu()
                logits = torch.nn.functional.softmax(logits, dim=1).numpy()
                label_list = self.labels.cpu()[output_nodes]


                for pred, label in zip(logits, label_list):
                    max_prob = pred.max().item()
                    pred_cls = pred.argmax()
                    all_y_true.append(label.item())
                    all_y_pred.append(pred_cls)
                    # Flag a prediction as uncertain below the class-scaled probability threshold.
                    if max_prob < self.params.unsure_rate / self.num_labels:
                        total_unsure += 1

                    elif pred_cls == label:
                        total_correct += 1
        macro_f1 = f1_score(all_y_true, all_y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(all_y_true, all_y_pred, average="weighted", zero_division=0)

        return total_correct, total_unsure,macro_f1,weighted_f1

    def save_model(self):
        state = {
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }
        # Save the model and optimiser state using the species and tissue names.
        torch.save(state, self.save_path / f"{self.params.species}-{self.params.tissue}.pt")

    def load_best_model(self):
        ckpt_path = self.save_path / f"{self.params.species}-{self.params.tissue}.pt"
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt['model'])
        print(f"Loaded best checkpoint from {ckpt_path.resolve()}")


    def save_prediction_csv(self, test_ids):
        """Export held-out predictions for paired model comparisons.

        The CSV contains local cell IDs from the external split, true and
        predicted class IDs, and the highest predicted class probability.
        """
        self.model.eval()
        sampler = MultiLayerNeighborSampler(
            [self.num_cells + self.num_genes] * self.params.n_layers
        )
        dataloader = DataLoader(
            self.graph,
            test_ids,
            sampler,
            batch_size=self.params.batch_size,
            shuffle=False,
            num_workers=self.params.num_workers,
            drop_last=False,
            device=self.device
        )

        result_dict = {}

        with torch.no_grad():
            for input_nodes, output_nodes, blocks in dataloader:
                blocks = [b.to(self.device) for b in blocks]
                logits = self.model(blocks).cpu()
                prob = F.softmax(logits, dim=1).numpy()
                label_list = self.labels.cpu()[output_nodes].numpy()
                pred_cls = np.argmax(prob, axis=1)
                max_p = np.max(prob, axis=1)

                for g_id, yt, yp, mp in zip(output_nodes.cpu().numpy(), label_list, pred_cls, max_p):
                    result_dict[int(g_id)] = (int(yt), int(yp), float(mp))

        rows = []
        for g_id in test_ids.cpu().numpy():
            yt, yp, mp = result_dict[int(g_id)]
            local_cell_id = int(g_id - self.num_genes)
            rows.append({"cell_id": local_cell_id, "y_true": yt, "y_pred": yp, "max_prob": mp})

        df = pd.DataFrame(rows)
        csv_path = self.result_save_dir / "scdeepsort_best.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved scDeepSort test predictions to {csv_path}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--random_seed", type=int, default=10086)
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="dropout probability")
    parser.add_argument("--gpu", type=int, default=-1,
                        help="GPU id, -1 for cpu")
    parser.add_argument("--filetype", default='csv', type=str, choices=['csv', 'gz'],
                        help='data file type, csv or gz')
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="Weight for L2 loss")
    parser.add_argument("--n_epochs", type=int, default=100,
                        help="number of training epochs")
    parser.add_argument("--dense_dim", type=int, default=64,
                        help="number of hidden gcn units")
    parser.add_argument("--hidden_dim", type=int, default=64,
                        help="number of hidden gcn units")
    parser.add_argument("--n_layers", type=int, default=1,
                        help="number of hidden gcn layers")
    parser.add_argument("--threshold", type=float, default=0,
                        help="the threshold to connect edges between cells and genes")
    parser.add_argument("--num_neighbors", type=int, default=0,
                        help="number of neighbors to sample in message passing process. 0 means all neighbors")
    parser.add_argument("--exclude_rate", type=float, default=0.005,
                        help="exclude some cells less than this rate.")
    parser.add_argument("--species", default='human', type=str, choices=['human', 'mouse'])
    parser.add_argument("--tissue", default="breast", type=str,
                        help="Tissue type (default: Testis)")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--num-workers",type=int,default=4)
    parser.add_argument("--early-stop", action="store_true", default=True)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--unsure_rate", type=float, default=2.,
                        help="the threshold to predict unsure cell")
    parser.add_argument("--test_rate", type=float, default=0.2)

    parser.add_argument("--external-split-dir", type=str, required=True, 
                        help="Use fixed splits exported by SpatialGraph instead of a built-in dataset.")
    parser.add_argument("--result-save-dir", type=str, required=True,
                    help="Directory for test outputs used in statistical comparisons.")

    params = parser.parse_args()  # command-line arguments
    if not Path(params.external_split_dir).is_dir(): parser.error("external split directory does not exist")
    pprint(vars(params))

    random.seed(params.random_seed)
    np.random.seed(params.random_seed)
    torch.manual_seed(params.random_seed)
    torch.cuda.manual_seed(params.random_seed)


    trainer = Trainer(params)
    trainer.fit()
