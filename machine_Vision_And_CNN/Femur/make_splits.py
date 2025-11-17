import os
from pathlib import Path
import numpy as np
import pandas as pd

from paths import CSVs_DIR

##--Settings--##
DATASET = Path(CSVs_DIR) / "dataset.csv"
TRAIN = Path(CSVs_DIR) / "train.csv"
VAL = Path(CSVs_DIR) / "val.csv"
TEST = Path(CSVs_DIR) / "test.csv"
SEED = 42

def is_test_mask(x):
    return str(x) in {"none", "None"}

def main():
    if not DATASET.exists():
        raise FileNotFoundError(f"dataset.csv not found: {DATASET}")

    df = pd.read_csv(DATASET)

    #Checks
    if not set(df.columns) >= {"xrays", "masks"}:
        raise ValueError(f"CSV is missing columns 'xrays and 'masks'. Found: {list.df.columns}")

    # Mask = none to test.csv
    df_test = df[df["masks"].map(is_test_mask)].copy()
    df_labeled = df[~df["masks"].map(is_test_mask)].copy()

    #What are the expected amounts in each
    if len(df_test) != 50 or len(df_labeled) != 100:
        raise AssertionError(f"Rows not correctly split: test={len(df_test)} (should be 50), labeled={len(df_labeled)} (should be 100).")

    # Mix up labeled img:s and split 80/20
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df_labeled))
    split_at = int(0.8*len(df_labeled))

    df_train = df_labeled.iloc[perm[:split_at]].reset_index(drop=True)
    df_val = df_labeled.iloc[perm[split_at:]].reset_index(drop=True)

    # Save
    df_train.to_csv(TRAIN, index=False)
    df_val.to_csv(VAL, index=False)
    df_test.to_csv(TEST, index=False)

    # print check list
    print("Split done, CSV:s saved to directory: ", CSVs_DIR)
    print(f"train.csv: {len(df_train)} rows (should be 80)")
    print(f"val.csv:   {len(df_val)} rows (should be 20)")
    print(f"test.csv:  {len(df_test)} rows (should be 50)")

if __name__ == "__main__":
    main()