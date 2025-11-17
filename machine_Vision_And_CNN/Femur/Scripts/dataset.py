# This file loads images and prepares training data entries
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2

#---HELP :D
def _to_chw_float01(img_gray_uint8: np.ndarray) -> torch.Tensor:
    # (H,W) uint8 -> (1, H, W) float32 in [0,1]
    xray = img_gray_uint8.astype(np.float32) / 255.0
    xray = np.expand_dims(xray, 0)
    return torch.from_numpy(xray)

def _read_gray(path: str)-> torch.Tensor:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert  img is not None, f"Image not found: {path}"
    return _to_chw_float01(img)

def _binarize01(xray: torch.Tensor) -> torch.Tensor:
    # Mask white = 255 and black=0, 0/1
    return (xray > 0.5).float()

def  _resolve_path(token: str, base_dir: Path) -> str:
    p = Path(token)

    if p.is_absolute() and p.exists():
        return str(p)
    if p.exists():
        return str(p)

    candidate = base_dir / token
    return str(candidate)

# ---- The Actual dataset -----
class KneeDataset(Dataset):

    def __init__(self, df, og_dir: str, mask_dir: str):
        self.df = df.reset_index(drop=True)
        self.og_dir = Path(og_dir)
        self.masks_dir = Path(mask_dir)

        cols = [c.lower().strip() for c in self.df.columns.tolist()]

        candidates = [
            ('xrays','masks'),('x','y'),('image','mask'),('img','mask'),('img_path','mask_path'),('path_img','path_masks'), ('image_path', 'mask_path')
        ]

        self.col_img, self.col_mask = None, None
        for a, b in candidates:
            if a in cols and b in cols:
                self.col_img = self.df.columns[cols.index(a)]
                self.col_mask = self.df.columns[cols.index(b)]
                break

            if self.col_img is None or self.col_mask is None:
                assert len(self.df.columns) >=2, "Nope."
                self.col_img = self.df.columns[0]
                self.col_mask = self.df.columns[1]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int):
        token_img = str(self.df.iloc[index][self.col_img]).strip()
        token_mask = str(self.df.iloc[index][self.col_mask]).strip()

        img_path = _resolve_path(token_img, self.og_dir)
        mask_path = _resolve_path(token_mask, self.masks_dir)

        #LOAD
        image = _read_gray(img_path)            # (1,H,W), float32 [0,1]
        mask = _binarize01(_read_gray(mask_path)) # (1,H,W), 0/1

        return {'image':image, 'mask':mask, 'img_path':img_path, 'mask_path':mask_path}