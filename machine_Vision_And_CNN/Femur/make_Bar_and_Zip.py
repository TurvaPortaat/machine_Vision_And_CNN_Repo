import os
import re
import zipfile
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from paths import CSVs_DIR, XRAY_DIR

## Settings them paths ##
CSVs_DIR = Path(CSVs_DIR)
DATASET = CSVs_DIR / "dataset.csv"
TRAIN = CSVs_DIR / "train.csv"
VAL = CSVs_DIR / "val.csv"
TEST = CSVs_DIR / "test.csv"

def guess_group_number():
    m = re.search(r"Group[_-]?(\d+)", Path(XRAY_DIR).name)
    if m:
        return int(m.group(1))
    # fallback: 5!
    return 5

GROUP_N = guess_group_number()
BAR_PNG = CSVs_DIR / "csv_bar_counts.png"
ZIPPATH = CSVs_DIR / f"csv_files_{GROUP_N}.zip"

def read_count(p: Path, required_name: str):
    if not p.exists():
        raise FileNotFoundError(f"Missing: {p} ({required_name})")
    df = pd.read_csv(p)
    return len(df)

def main():
    os.makedirs(CSVs_DIR, exist_ok=True)

    counts= {
        "train.csv": read_count(TRAIN, "train.csv"),
        "val.csv": read_count(VAL, "val.csv"),
        "test.csv": read_count(TEST, "test.csv"),
    }

    if DATASET.exists():
        counts["dataset.csv"] = read_count(DATASET, "dataset.csv")

        plt.figure()
        labels = list(counts.keys())
        values = [counts[k] for k in labels]
        plt.bar(labels, values)
        plt.title("Sample counts per CSV")
        plt.xlabel("CSV file")
        plt.ylabel("Number of samples")
        plt.tight_layout()
        plt.savefig(BAR_PNG, dpi=200)
        plt.close()

        with zipfile.ZipFile(ZIPPATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if DATASET.exists():
                zf.write(DATASET, arcname="dataset.csv")
            zf.write(TRAIN, arcname="train.csv")
            zf.write(VAL, arcname="val.csv")
            zf.write(TEST, arcname="test.csv")

    print("Bar chart: ", BAR_PNG)
    print("ZIP done: ", ZIPPATH)
    for k, v in counts.items():
        print(f"{k:12s}: {v}")

if __name__ == "__main__":
    main()