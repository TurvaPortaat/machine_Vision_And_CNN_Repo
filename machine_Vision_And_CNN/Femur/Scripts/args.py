# Defines arguments for configuring the pipeline.
# Like Directories, Epochs and Fine-tuning parameters.
import argparse
from argparse import ArgumentParser
from email.policy import default
from pathlib import Path

from Femur.paths import CSVs_DIR


def get_args():

    parser = argparse.ArgumentParser(description='Model training options')

    ROOT = Path(__file__).resolve().parent.parent   # Femur/
    CSV_DIR = ROOT / "DATA" / "CSVs"               # Femur/Data/CSVs
    OG_DIR = ROOT / "DATA" / "Group_5_OG"
    MASKS_DIR = ROOT / "DATA" / "Group_5_Masks"

    parser.add_argument('-csv_dir', type=str, default=str(CSV_DIR))
    parser.add_argument('-og_dir', type=str, default=str(OG_DIR))
    parser.add_argument('masks_dir', type=str, default=str(MASKS_DIR))

    parser.add_argument('-batch_size', type=int, default=16,
                        choices=[16, 32, 64])

    parser.add_argument('-lr', type=float, default=1e-3)

    parser.add_argument('-wd', type=float, default=1e-5)

    parser.add_argument('-epochs', type=float, default=10)

    parser.add_argument('-out_dir', type=str, default='session')

    args = parser.parse_args()

    return args


