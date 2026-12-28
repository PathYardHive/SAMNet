"""Re-score the original frozen transfer against the same external RNA reference family."""

import argparse
from pathlib import Path

import pandas as pd

from prepare_inputs import ANALYSIS, LINEAGES
from run_replication import FIVE_LINEAGES, paired_stratum_contrast, pair_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "output/sample2_reference")
    args = parser.parse_args()
    original_path = ANALYSIS / "breast_cross_section_transfer" / "results" / "sample2_scoring_cells.csv.gz"
    manifest_path = ANALYSIS / "external_reference_validation" / "results" / "sample2_scoring_manifest.csv.gz"
    original = pd.read_csv(original_path, usecols=["cell_id", "Baseline_lineage", "SAMNet_lineage", "target_block"])
    reference = pd.read_csv(manifest_path, usecols=["cell_id", "transfer_label", "transfer_accepted", "transfer_boundary"])
    roster = original.merge(reference, on="cell_id", validate="one_to_one").rename(columns={
        "Baseline_lineage": "Baseline", "SAMNet_lineage": "SAMNet", "target_block": "block",
        "transfer_label": "reference_lineage", "transfer_accepted": "reference_valid",
        "transfer_boundary": "boundary_5of8",
    })
    if len(roster) != len(original) or len(roster) != len(reference):
        raise ValueError("Original predictions and the external reference validation Sample2 reference do not match one to one")
    roster[["Baseline", "SAMNet"]] = roster[["Baseline", "SAMNet"]].replace({"Fibroblast": "Mesenchymal"})
    valid, edge = roster.reference_valid, roster.boundary_5of8
    if (int(valid.sum()), int(edge.sum())) != (78276, 4399):
        raise ValueError("Sample2 external reference counts differ from the external reference validation audit")
    results, contrasts = [], []
    for name, labels in (("six_lineages", LINEAGES), ("five_lineages_excluding_rare_B", FIVE_LINEAGES)):
        for stratum, mask in (("overall", valid), ("boundary", edge), ("non_boundary", valid & ~edge)):
            row, _ = pair_rows(roster, mask, labels, name, stratum)
            results.append(row)
        contrasts.extend(paired_stratum_contrast(roster, labels, name))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output / "sample2_external_reference_comparator.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.output / "sample2_external_boundary_contrast.csv", index=False)
    print(pd.DataFrame(results)[["analysis", "stratum", "n", "macro_f1_delta_pp",
                                  "macro_f1_delta_ci_low_pp", "macro_f1_delta_ci_high_pp"]].to_string(index=False))
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    main()

