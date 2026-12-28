"""Audit the independent breast slices and freeze a common external RNA reference."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors


ANALYSIS = Path(__file__).resolve().parents[1]
REFERENCE = (ANALYSIS.parent / "local_reference_data/panel_refs/Breast_Sample2_GSE176078_6donors.npz")
ORIGINAL_ALIGNMENT = ANALYSIS / "breast_cross_section_transfer" / "results" / "gene_alignment.csv"
SAMPLES = {"B1_2": ("GSM9509173", "B1"), "B4": ("GSM9509165", "B4")}
LINEAGES = ("B_lineage", "Endothelial", "Epithelial", "Mesenchymal", "Myeloid", "T_NK")
COMPARTMENTS = {
    "B_lineage": "Immune", "Myeloid": "Immune", "T_NK": "Immune",
    "Endothelial": "Stroma", "Mesenchymal": "Stroma", "Epithelial": "Epithelial",
}


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for buffer in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(buffer)
    return sha256.hexdigest()


def find_matrix(raw, sample):
    preferred = raw / f"{sample}_cell_feature_matrix.h5"
    source_retry = raw / "B1_2_counts_download.h5"
    for path in (preferred, source_retry) if sample == "B1_2" else (preferred,):
        if not path.is_file():
            continue
        try:
            with h5py.File(path, "r") as file:
                assert file["matrix/shape"].shape == (2,)
            return path
        except OSError:
            continue
    raise FileNotFoundError(f"No complete GEO matrix available for {sample} in {raw}")


def read_slice(raw, sample):
    matrix_path = find_matrix(raw, sample)
    coordinate_path = raw / f"{sample}_cells.parquet.gz"
    with h5py.File(matrix_path, "r") as file:
        matrix = file["matrix"]
        ids = pd.Index(matrix["barcodes"].asstr()[:], name="cell_id")
        features = pd.DataFrame({
            "gene_id": matrix["features/id"].asstr()[:],
            "symbol": matrix["features/name"].asstr()[:],
            "type": matrix["features/feature_type"].asstr()[:],
            "feature_index": np.arange(matrix["shape"][0]),
        })
        counts = csr_matrix((matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                            shape=tuple(matrix["shape"][:][::-1]))
        counts.eliminate_zeros()
    with gzip.open(coordinate_path, "rb") as file:
        coord = pd.read_parquet(file, columns=["cell_id", "x_centroid", "y_centroid"])
    coord = coord.set_index("cell_id", verify_integrity=True)
    if not ids.is_unique or len(ids) != len(coord) or (coord.index.get_indexer(ids) < 0).any():
        raise ValueError(f"Count-matrix and coordinate IDs differ for {sample}")
    coords = coord.loc[ids].to_numpy()
    if not np.isfinite(coords).all() or (counts.data < 0).any():
        raise ValueError(f"Invalid coordinates or counts in {sample}")
    genes = features.loc[features.type.eq("Gene Expression")].set_index("gene_id", verify_integrity=True)
    if not genes.index.str.fullmatch(r"ENSG\d+(\.\d+)?").all() or not genes.symbol.is_unique:
        raise ValueError(f"Unexpected Ensembl IDs or duplicate symbols for {sample}")
    accession, donor = SAMPLES[sample]
    audit = {
        "accession": accession, "donor": donor, "segmented_cells": len(ids), "panel_genes": len(genes),
        "counts_sha256": digest(matrix_path), "coordinates_sha256": digest(coordinate_path),
        "unique_matrix_barcodes_matching_coordinates": len(ids),
    }
    return SimpleNamespace(ids=ids, coords=coords, counts=counts, genes=genes, audit=audit)


def align_genes(source, target):
    old = pd.read_csv(ORIGINAL_ALIGNMENT).set_index("gene_id")["present_in_both"]
    merged = source.genes[["symbol"]].join(target.genes[["symbol"]], lsuffix="_B1_2", rsuffix="_B4").sort_index()
    if not (merged.symbol_B1_2 == merged.symbol_B4).all():
        raise ValueError("Shared Ensembl IDs have inconsistent gene symbols")
    for name, dataset in (("B1_2", source), ("B4", target)):
        indices = dataset.genes.loc[merged.index, "feature_index"]
        merged[f"detected_cells_{name}"] = dataset.counts[:, indices].getnnz(axis=0)
    merged["detected_in_both"] = merged.filter(like="detected_cells_").gt(0).all(axis=1)
    merged["in_rep1_sample2_shared_panel"] = merged.index.isin(old.index[old])
    return merged


def normalized_rank(array):
    rank = rankdata(array, axis=1).astype(np.float32)
    rank -= rank.mean(axis=1, keepdims=True)
    return rank / np.maximum(np.linalg.norm(rank, axis=1, keepdims=True), 1e-10)


def score_profiles(cells, profile_rank, profile_labels):
    correlation = normalized_rank(cells) @ profile_rank.T
    return np.column_stack([np.quantile(correlation[:, profile_labels == label], 0.8, axis=1)
                            for label in LINEAGES])


def reference_profiles(panel):
    with np.load(REFERENCE) as archive:
        names = pd.Index(archive["genes"])
        common = pd.Index(panel.loc[panel.detected_in_both, "symbol_B1_2"]).intersection(names, sort=False)
        expr = archive["expression"][:, names.get_indexer(common)]
        labels, donors = archive["labels"], archive["groups"]
    normalized = expr / np.maximum(expr.sum(axis=1, keepdims=True), 1e-10) * 10000
    profile_labels, profile_donors, profiles = [], [], []
    for donor in np.unique(donors):
        for label in LINEAGES:
            use = (donors == donor) & (labels == label)
            if use.any():
                profiles.append(normalized[use].mean(axis=0))
                profile_labels.append(label)
                profile_donors.append(donor)
    profile_rank = normalized_rank(np.stack(profiles))
    profile_labels = np.asarray(profile_labels)
    profile_donors = np.asarray(profile_donors)
    held_out = np.empty(len(expr), dtype="<U11")
    for donor in np.unique(donors):
        included = profile_donors != donor
        test = donors == donor
        scores = score_profiles(expr[test], profile_rank[included], profile_labels[included])
        held_out[test] = np.asarray(LINEAGES)[scores.argmax(axis=1)]
    metrics = {
        "reference": "GSE176078, frozen six-donor reference used in external reference validation",
        "reference_sha256": digest(REFERENCE), "reference_cells": len(expr),
        "reference_donors": len(np.unique(donors)), "shared_expressed_reference_genes": len(common),
        "leave_one_reference_donor_out_accuracy": accuracy_score(labels, held_out),
        "leave_one_reference_donor_out_macro_f1": f1_score(labels, held_out, labels=LINEAGES, average="macro"),
        "method": "Panel-normalized donor-lineage mean profiles, Spearman correlation, 80th percentile across donors",
    }
    return common, profile_rank, profile_labels, metrics


def annotate(dataset, common, profile_rank, profile_labels):
    symbols = dataset.genes.set_index("symbol", verify_integrity=True)
    counts = dataset.counts[:, symbols.loc[common, "feature_index"]]
    scores = np.concatenate([
        score_profiles(counts[start:start + 2000].toarray(), profile_rank, profile_labels)
        for start in range(0, len(dataset.ids), 2000)
    ])
    order = scores.argsort(axis=1)
    labels = np.asarray(LINEAGES)[order[:, -1]]
    top = scores[np.arange(len(scores)), order[:, -1]]
    margin = top - scores[np.arange(len(scores)), order[:, -2]]
    detected = counts.getnnz(axis=1)
    accepted = (top >= 0.20) & (margin >= 0.05) & (detected >= 10)
    strict = (top >= 0.30) & (margin >= 0.10) & (detected >= 10)
    return pd.DataFrame({
        "cell_id": dataset.ids, "reference_lineage": labels, "score": top,
        "margin": margin, "detected_shared_genes": detected, "reference_valid": accepted,
        "reference_valid_strict": strict,
    })


def boundaries(dataset, labels):
    comp = labels.reference_lineage.map(COMPARTMENTS).to_numpy()
    index = np.arange(len(comp))[:, None]
    near = NearestNeighbors(n_neighbors=9, algorithm="kd_tree").fit(dataset.coords).kneighbors(
        dataset.coords, return_distance=False)
    other = near != index
    near = near[other & (other.cumsum(axis=1) <= 8)].reshape(-1, 8)
    valid = labels.reference_valid.to_numpy()
    different = (comp[near] != comp[:, None]) & valid[near]
    count = different.sum(axis=1)
    all_neighbours = valid[near].all(axis=1)
    labels["valid_different_neighbours"] = count
    labels["boundary_5of8"] = valid & (count >= 5)
    labels["complete_neighbour_boundary_5of8"] = labels.boundary_5of8 & all_neighbours
    return labels


def profile_summary(labels):
    view = labels.loc[labels.reference_valid]
    n = len(view)
    return {
        "accepted_reference_labels": n,
        "accepted_coverage": n / len(labels),
        "strict_reference_labels": int(labels.reference_valid_strict.sum()),
        "accepted_by_lineage": view.reference_lineage.value_counts().sort_index().to_dict(),
        "boundaries": int(labels.boundary_5of8.sum()),
        "complete_neighbour_boundaries": int(labels.complete_neighbour_boundary_5of8.sum()),
        "boundary_by_lineage": labels.loc[labels.boundary_5of8, "reference_lineage"].value_counts().sort_index().to_dict(),
    }


def run(raw, output):
    output.mkdir(parents=True, exist_ok=True)
    datasets = {key: read_slice(raw, key) for key in SAMPLES}
    panel = align_genes(*datasets.values())
    panel.to_csv(output / "gene_alignment.csv")
    profile = reference_profiles(panel)
    audit = {
        "inputs": {}, "shared_ensembl_ids": len(panel), "shared_ids_detected_in_both": int(panel.detected_in_both.sum()),
        "shared_ids_also_in_rep1_sample2": int(panel.in_rep1_sample2_shared_panel.sum()),
        "reference": profile[-1],
        "note": "RNA reference labels reconstructed by the frozen external reference validation transfer rule. No model predictions or spatial coordinates enter label assignment.",
        "boundary": "Valid central label and at least five valid neighbours in other compartments among the original eight nearest segmented cells.",
    }
    for key, dataset in datasets.items():
        labels = boundaries(dataset, annotate(dataset, *profile[:3]))
        labels.to_csv(output / f"{key}_reference_audit.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        audit["inputs"][key] = {**dataset.audit, **profile_summary(labels)}
    (output / "input_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "output/independent_breast")
    args = parser.parse_args()
    run(args.raw, args.output)


if __name__ == "__main__":
    main()

