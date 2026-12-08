import os
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.neighbors import NearestNeighbors

# Config
DATA_DIR = r"./data/Xenium_V1_human_Pancreas_FFPE_outs"
CELLS_PATH = os.path.join(DATA_DIR, "cells.csv.gz")
ANNOTATION_PATH = r"./data/annotations/pancreas_cell_type_annotation_high_confidence.csv.gz"
# ANNOTATION_PATH = r"./data/annotations/GSM9049384_MERFISH_cell_annotation.csv.gz"
SAVE_DIR = r"./boundary/results/MERFISH_Lung"

K = 8
THRESHOLD = 0.625

class BoundaryDetector:
    def __init__(self):
        self.data = None
        self.coords = None
        self.labels = None
        self.boundary_mask = None
        self.heterogeneity = None

    def load_data(self):
        print("Loading Cell Coordinates and Annotations...")
        # Read files
        cells = pd.read_csv(CELLS_PATH)
        anno = pd.read_csv(ANNOTATION_PATH)

        # Alignment
        cells["cell_id"] = (cells["cell_id"].astype(str).str.strip())
        anno["cell_id"] = (anno["cell_id"].astype(str).str.strip())

        self.data = pd.merge(cells,anno[["cell_id", "cell_type"]],on="cell_id",how="inner")
        self.coords = self.data[["x_centroid", "y_centroid"]].values.astype(np.float32)
        # print("Loading MERFISH Cell Coordinates and Annotations...")
        # # MERFISH: read the annotation csv directly (cell_id / x_centroid / y_centroid / cell_type)
        # anno = pd.read_csv(ANNOTATION_PATH)
        # anno["cell_id"] = anno["cell_id"].astype(str).str.strip()
        # self.data = anno.copy()

        # extract the spatial coordinates
        self.coords = self.data[["x_centroid", "y_centroid"]].values.astype(np.float32)
        # self.labels = self.data["cell_type"].values
        # # SUPER_LABEL mapping for Breast_Rep1
        # SUPER_LABEL = {
        #     "Luminal_Tumor":"Tumor",
        #     "Basal_Tumor":"Tumor",
        #     "Luminal_Proliferating":"Tumor",
        #     "Basal_Secretory":"Tumor",

        #     "CAF":"Stroma",
        #     "Pericyte":"Stroma",
        #     "Endothelial":"Stroma",

        #     "Macrophage":"Immune",
        #     "CD4_T":"Immune",
        #     "CD8_NK":"Immune",
        #     "Treg":"Immune",
        #     "B_Cell":"Immune",
        #     "Plasma_Cell":"Immune",
        #     "Mast_Cell":"Immune",
        # }
        # # SUPER_LABEL mapping for Breast_Sample2
        # SUPER_LABEL = {
        #     "Luminal_Tumor": "Tumor",
        #     "Basal_Tumor": "Tumor",

        #     "CAF": "Stroma",
        #     "Endothelial": "Stroma",

        #     "Macrophage": "Immune",
        #     "CD4_T": "Immune",
        #     "CD8_NK": "Immune",
        #     "B_Cell": "Immune",
        #     "Plasma_Cell": "Immune",
        #     "Mast_Cell": "Immune",
        #     "Dendritic_Cell": "Immune",

        #     "Adipocyte": "Adipocyte"
        # }
        # # SUPER_LABEL mapping for Lung
        # SUPER_LABEL = {
        #     "Lung_Adenocarcinoma": "Tumor",
        #     "Lung_Cancer_Proliferating": "Tumor",

        #     "CAF": "Stroma",
        #     "Endothelial": "Stroma",
        #     "Vascular_Smooth_Muscle": "Stroma",

        #     "Macrophage": "Immune",
        #     "CD4_T": "Immune",
        #     "B_Cell": "Immune",
        #     "Plasma_Cell": "Immune",
        #     "Dendritic_Cell": "Immune",
        #     "Mast_Cell": "Immune",

        #     "Bronchial_Epithelium": "Epithelial",
        #     "Alveolar_Epithelium": "Epithelial"
        # }
        # # SUPER_LABEL mapping for Brain
        # SUPER_LABEL = {
        #     "Astrocyte": "Glial",
        #     "Endothelial": "Vascular",
        #     "Lymphocyte_TNK": "Immune",
        #     "Microglia_Activated": "Immune",
        #     "Neuron_GABAergic": "Neuron",
        #     "Neuron_Glutamatergic": "Neuron",
        #     "OPC": "Glial",
        #     "Oligodendrocyte": "Glial",
        #     "Pericyte_Vascular_Mural": "Vascular"
        # }
        # # SUPER_LABEL mapping for Brain2
        # SUPER_LABEL = {
        #     "Astrocyte_Reactive": "Glial",
        #     "CD8_NK": "Immune",
        #     "Endothelial": "Vascular",
        #     "Fibroblast": "Stroma",
        #     "Microglia_Activated": "Immune",
        #     "Neuron_GABAergic": "Neuron",
        #     "Neuron_Glutamatergic": "Neuron",
        #     "OPC": "Glial",
        #     "Oligodendrocyte": "Glial"
        # }
        # # SUPER_LABEL mapping for Kidney
        # SUPER_LABEL = {
        #     "CD4_T": "Immune",
        #     "CD8_T": "Immune",
        #     "Endothelial": "Vascular",
        #     "Fibroblast": "Stroma",
        #     "Macrophage": "Immune",
        #     "Mast_Cell": "Immune",
        #     "Mesangial_Cell": "Stroma",
        #     "Mixed_Cell": "Mixed",
        #     "Pericyte": "Stroma",
        #     "Plasma_Cell": "Immune",
        #     "Vascular_Smooth_Muscle": "Stroma"
        # }
        # # SUPER_LABEL mapping for Pancreas
        # SUPER_LABEL = {
        #     "Cycling Epithelial": "Epithelial",
        #     "Cycling_Epithelial_Tumor": "Tumor",
        #     "Endocrine_Cell": "Epithelial",
        #     "Endothelial": "Vascular",
        #     "Epithelial": "Epithelial",
        #     "Epithelial_Tumor": "Tumor",
        #     "Fibroblast": "Stroma",
        #     "Macrophage": "Immune",
        #     "Mast_Cell": "Immune",
        #     "Monocyte": "Immune",
        #     "Plasma_Cell": "Immune",
        #     "Secretory_Epithelial": "Epithelial",
        #     "Smooth_Muscle_Perivascular": "Stroma",
        #     "T_cell": "Immune"
        # }
        # SUPER_LABEL mapping for MERFISH_Lung
        SUPER_LABEL = {
            "Tumor_Epithelial": "Tumor",
            "Endothelial": "Stroma",
            "Fibroblast_CAF": "Stroma",
            "B_cell": "Immune",
            "Macrophage": "Immune",
            "Plasma_cell": "Immune",
            "T_cell": "Immune",
            "Epithelial_like": "Epithelial",
            # unassigned
            "Unassigned": "Unknown"
        }
        # fill missing cell_type with Unknown to avoid NaN
        self.super_labels = self.data["cell_type"].map(SUPER_LABEL).fillna("Unknown").values
        # self.super_labels =self.data["cell_type"].map(SUPER_LABEL).values

        #print(f"Total Cells : {len(cells)}")
        print(f"Total Cells : {len(anno)}")
        print(f"Labeled Cells : {len(self.data)}")
        print(self.data["cell_type"].value_counts())
        print(f"Coordinate Shape : {self.coords.shape}")
        print(f"Number of Classes : {self.data['cell_type'].nunique()}")

        return self.coords, self.super_labels

    def build_knn(self, k=8):
        print("Building Spatial KNN Graph...")

        nbrs = NearestNeighbors(n_neighbors=k + 1,algorithm="kd_tree",metric="euclidean",n_jobs=-1)
        nbrs.fit(self.coords)
        distances, indices = nbrs.kneighbors(self.coords)

        self.neighbor_idx = indices[:, 1:]
        self.neighbor_dist = distances[:, 1:]

        print(f"Neighbor Index Shape : {self.neighbor_idx.shape}")
        print(f"Neighbor Distance Shape : {self.neighbor_dist.shape}")
        print("Example")
        print("Cell 0")
        print("Neighbors :", self.neighbor_idx[0])
        print("Distance :", np.round(self.neighbor_dist[0], 2))

        return self.neighbor_idx

    def compute_heterogeneity(self):
        """
        Compute neighborhood heterogeneity score.
        H_i = (# of neighbors with different labels) / K
        """
        print("Computing Neighborhood Heterogeneity...")
        # label of each cell itself
        center_labels = self.super_labels
        # labels of all neighbours of each cell (N,K)
        neighbor_labels = self.super_labels[self.neighbor_idx]
        # whether the labels differ (N,K)
        different = (neighbor_labels != center_labels[:, None])
        # heterogeneous fraction (N,)
        self.heterogeneity = different.mean(axis=1)

        print(f"Heterogeneity Shape : {self.heterogeneity.shape}")
        print("Statistics")
        print(f"Min  : {self.heterogeneity.min():.3f}")
        print(f"Max  : {self.heterogeneity.max():.3f}")
        print(f"Mean : {self.heterogeneity.mean():.3f}")
        print(f"Std  : {self.heterogeneity.std():.3f}")

        print("Quartiles")
        print(pd.Series(self.heterogeneity).describe())

        values, counts = np.unique(self.heterogeneity, return_counts=True)

        print("\nHeterogeneity Distribution")
        for v, c in zip(values, counts):
            print(f"{v:>5.3f} : {c:>8d} ({c/len(self.heterogeneity)*100:6.2f}%)")

        return self.heterogeneity

    def analyze_neighbor_composition(self):
        """
        Analyze neighborhood composition for every cell.
        For each cell, compute:
            neighbor_tumor
            neighbor_immune
            neighbor_stroma
            major_neighbor
            interface
        """
        print("Analyzing Neighbor Composition...")
        neighbor_tumor = []
        neighbor_immune = []
        neighbor_stroma = []
        # neighbor_adipo = []
        neighbor_epithelial =[]
        #neighbor_neuron = []
        #neighbor_glial = []
        # neighbor_vascular = []
        # neighbor_mixed = []
        major_neighbor = []
        interface = []

        K = self.neighbor_idx.shape[1]
        for i in range(len(self.data)):
            center = self.super_labels[i]
            neigh = self.super_labels[self.neighbor_idx[i]]
            counter = Counter(neigh)

            # composition
            tumor_ratio = counter.get("Tumor", 0) / K
            immune_ratio = counter.get("Immune", 0) / K
            stroma_ratio = counter.get("Stroma", 0) / K
            # adipo_ratio = counter.get("Adipocyte", 0) / K
            epi_ratio = counter.get("Epithelial", 0) / K
            #neuron_ratio = counter.get("Neuron", 0) / K
            #glial_ratio = counter.get("Glial", 0) / K
            # vascular_ratio = counter.get("Vascular", 0) / K
            # mixed_ratio = counter.get("Mixed",0) / K
            neighbor_tumor.append(tumor_ratio)
            neighbor_immune.append(immune_ratio)
            neighbor_stroma.append(stroma_ratio)
            # neighbor_adipo.append(adipo_ratio)
            neighbor_epithelial.append(epi_ratio)
            #neighbor_neuron.append(neuron_ratio)
            #neighbor_glial.append(glial_ratio)
            # neighbor_vascular.append(vascular_ratio)
            # neighbor_mixed.append(mixed_ratio)

            # Internal
            if not self.boundary_mask[i]:
                major_neighbor.append(center)
                interface.append("Internal")
                continue

            # remove self
            counter.pop(center, None)
            if len(counter) == 0:
                major_neighbor.append(center)
                interface.append("Internal")
                continue

            # dominant neighbor
            major = counter.most_common(1)[0][0]
            major_neighbor.append(major)
            pair = sorted([str(center), str(major)])
            interface.append(f"{pair[0]}-{pair[1]}")

        self.neighbor_tumor = neighbor_tumor
        self.neighbor_immune = neighbor_immune
        self.neighbor_stroma = neighbor_stroma
        # self.neighbor_adipo = neighbor_adipo
        self.neighbor_epithelial = neighbor_epithelial
        #self.neighbor_neuron = neighbor_neuron
        #self.neighbor_glial = neighbor_glial
        # self.neighbor_vascular = neighbor_vascular
        # self.neighbor_mixed = neighbor_mixed
        self.major_neighbor = major_neighbor
        self.interface = interface
        print("Neighbor Composition Finished.")
        print(pd.Series(interface).value_counts())

    def detect_boundary(self, threshold=THRESHOLD):
        """
        Detect boundary cells based on neighborhood heterogeneity.
        Parameters
        threshold : float
            Boundary threshold.
            Default = 0.375 (>=3 heterogeneous neighbors when K=8)
        """
        print("Detecting Boundary Cells...")
        self.threshold = threshold
        # Boundary Mask
        self.boundary_mask = self.heterogeneity >= threshold

        # Statistics
        self.n_boundary = int(self.boundary_mask.sum())
        self.n_internal = len(self.boundary_mask) - self.n_boundary

        self.boundary_ratio = self.n_boundary / len(self.boundary_mask)

        print(f"Threshold        : {threshold:.3f}")
        print(f"Boundary Cells   : {self.n_boundary}")
        print(f"Internal Cells   : {self.n_internal}")
        print(f"Boundary Ratio   : {self.boundary_ratio*100:.2f}%")

        return self.boundary_mask

    def save_results(self, save_dir=SAVE_DIR):
        """
        Save boundary detection results.

        Parameters
        ----------
        save_dir : str
            Output directory.
        """
        print("Saving Results...")
        os.makedirs(save_dir, exist_ok=True)

        # Save boundary information
        boundary_df = self.data.copy()
        boundary_df["heterogeneity"] = self.heterogeneity
        boundary_df["boundary"] = self.boundary_mask.astype(int)
        boundary_df["boundary_type"] = np.where(self.boundary_mask,"Boundary","Internal")
        boundary_df["super_type"] = self.super_labels
        boundary_df["neighbor_tumor"] = self.neighbor_tumor
        boundary_df["neighbor_immune"] = self.neighbor_immune
        boundary_df["neighbor_stroma"] = self.neighbor_stroma
        # boundary_df["neighbor_adipocyte"] = self.neighbor_adipo
        boundary_df["neighbor_epithelial"] = self.neighbor_epithelial
        #boundary_df["neighbor_neuron"] = self.neighbor_neuron
        #boundary_df["neighbor_glial"] = self.neighbor_glial
        #boundary_df["neighbor_vascular"] = self.neighbor_vascular
        # boundary_df["neighbor_mixed"] = self.neighbor_mixed
        boundary_df["major_neighbor"] = self.major_neighbor
        boundary_df["interface"] = self.interface
        boundary_df["heterogeneous_neighbors"] = (self.heterogeneity * self.neighbor_idx.shape[1]).astype(int)
        boundary_df["homogeneous_neighbors"] = (self.neighbor_idx.shape[1] - boundary_df["heterogeneous_neighbors"])

        csv_path = os.path.join(save_dir, "boundary_info.csv")
        boundary_df.to_csv(csv_path, index=False)

        # Save boundary mask
        mask_path = os.path.join(save_dir, "boundary_mask.npy")
        np.save(mask_path, self.boundary_mask)

        # Save heterogeneity score
        hetero_path = os.path.join(save_dir, "heterogeneity.npy")
        np.save(hetero_path, self.heterogeneity)

        # Save summary
        summary_path = os.path.join(save_dir, "summary.txt")
        with open(summary_path, "w") as f:

            f.write("Boundary Detection Summary\n")

            f.write(f"Total Cells      : {len(self.data)}\n")
            f.write(f"Boundary Cells   : {self.n_boundary}\n")
            f.write(f"Internal Cells   : {self.n_internal}\n")
            f.write(f"Boundary Ratio   : {self.boundary_ratio*100:.2f}%\n\n")

            f.write(f"K                : {self.neighbor_idx.shape[1]}\n")
            f.write(f"Threshold        : {self.threshold:.3f}\n")

if __name__ == "__main__":

    detector = BoundaryDetector()
    detector.load_data()
    detector.build_knn()
    detector.compute_heterogeneity()
    detector.detect_boundary()
    detector.analyze_neighbor_composition()
    detector.save_results()
