import os
import re
from pathlib import Path

import pandas as pd

from paths import XRAY_DIR, MASK_DIR, CSVs_DIR

#----settings----

OUT_CSV = Path(CSVs_DIR) /"dataset.csv"
REQUIRED_TEST_COUNT = 50
RANDOM_SEED = 42

# List all X-ray images
def is_img(name):
    name = name.lower()
    return name.endswith((".png", ".jpg", ".jpeg")) # In case if someone missed the formatting guide

def int_stem(fname: str):
    m = re.search(r"\d+", Path(fname).stem)
    return int(m.group()) if m else float("inf")

# Read from disk
xray_files = sorted([f for f in os.listdir(XRAY_DIR)if is_img(f)], key=int_stem)
mask_files_set = {f for f in os.listdir(MASK_DIR) if is_img(f)}

# OG Non mask ones
missing = [f for f in xray_files if f not in mask_files_set]

# Full testset untill there's 50 files

test_set = set(missing)
if len(test_set) < REQUIRED_TEST_COUNT:
    need = REQUIRED_TEST_COUNT - len(test_set)
    # candidates, not the existing ones.
    candidates = [f for f in xray_files if (f in mask_files_set) and (f not in test_set)]
    candidates.sort(key=int_stem, reverse=True)
    test_set.update(candidates[:need])

# Build rows for testset
data_rows = []

for fname in xray_files:
    x_path = str(Path(XRAY_DIR)/fname)
    if fname in test_set:
        data_rows.append({"xrays": x_path, "masks":"none"})
    else:
        data_rows.append({"xrays": x_path, "masks":str(Path(MASK_DIR)/fname)})

# Save and check
Path(CSVs_DIR).mkdir(parents=True,exist_ok=True)
df = pd.DataFrame(data_rows, columns=["xrays", "masks"])
df.to_csv(OUT_CSV, index=False)

none_count = sum(1 for v in df["masks"] if str(v)=="none")
labeled_count = len(df) - none_count
assert none_count == REQUIRED_TEST_COUNT, f"TEST count != {REQUIRED_TEST_COUNT}:{none_count}"

# What is happening
def file_index_from_path(p: str):
    name = Path(p).name
    m = re.fullmatch(r"(\d+)\.[^.]+", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else None

# Base names
test_rows = df[df["masks"] == "none"].copy()
test_rows["basename"] = test_rows["xrays"].map(lambda s: Path(s).name)
test_rows["idx"] = test_rows["xrays"].map(file_index_from_path)

test_rows_sorted = test_rows.sort_values("idx", kind="stable")

first10_idx = test_rows_sorted["idx"].head(10).tolist()
last10_idx  = test_rows_sorted["idx"].tail(10).tolist()
first10_base = test_rows_sorted["basename"].head(10).tolist()
last10_base  = test_rows_sorted["basename"].tail(10).tolist()

print(f"Dataset CSV created succesfully: {OUT_CSV}")
print("Rows created:", len(df))
print("Test files with (mask == 'none'):", (df["masks"]=="none").sum())
print("Labeled:", (df["masks"]!="none").sum())
print("First 10 test indices:", first10_idx)
print("Last 10  test indices:", last10_idx)
print("First 10 test basenames:", first10_base)
print("Last 10  test basenames:", last10_base)