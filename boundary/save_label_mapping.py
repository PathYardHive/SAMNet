import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

ANNOTATION_PATH = "./data/annotations/GSM9049384_MERFISH_cell_annotation.csv.gz"
SAVE_PATH = "./boundary/results/MERFISH_Lung/label_mapping.txt"

def save_label_mapping():
    print("Loading annotation...")
    anno = pd.read_csv(ANNOTATION_PATH)
    le = LabelEncoder()
    le.fit(anno["cell_type"])
    os.makedirs(os.path.dirname(SAVE_PATH),exist_ok=True)
    with open(SAVE_PATH,"w") as f:
        f.write("Label Mapping")
        for idx, cell_type in enumerate(le.classes_):
            f.write(f"{idx}\t{cell_type}\n")

    print("\nLabel Mapping:")
    for idx, cell_type in enumerate(le.classes_):
        print(idx,"->",cell_type)

    print("\nSaved:")
    print(SAVE_PATH)

if __name__ == "__main__":
    save_label_mapping()
