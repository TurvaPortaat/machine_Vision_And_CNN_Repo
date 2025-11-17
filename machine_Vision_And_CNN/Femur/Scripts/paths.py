from pathlib import Path
import csv
import os

BASE_DIR = r"C:\Users\Kikke\Desktop\machine_Vision_And_CNN\Femur"

DATA_DIR = os.path.join(BASE_DIR, "DATA")
XRAY_DIR = os.path.join(DATA_DIR, "Group_5_OG")
MASK_DIR = os.path.join(DATA_DIR, "Group_5_Masks")
CSVs_DIR = os.path.join(DATA_DIR, "CSVs")

os.makedirs(CSVs_DIR, exist_ok=True)

# from paths import XRAY_DIR, MASK_DIR, CSVs_DIR

