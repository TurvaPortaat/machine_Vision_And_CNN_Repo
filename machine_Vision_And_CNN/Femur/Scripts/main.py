import torch
from args import get_args
import os
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from dataset import KneeDataset
from torch.utils.data import DataLoader
from model import UNetLext
from trainer import train_model

from pathlib import Path

def main():
    args = get_args()

    train_csv = os.path.join(args.csv_dir, 'train.csv')
    val_csv = os.path.join(args.csv_dir, 'val.csv')

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    # Preparing our dataset
    train_dataset = KneeDataset(train_df, og_dir=args.og_dir, mask_dir=args.mask_dir)
    val_dataset = KneeDataset(val_df, og_dir=args.og_dir, mask_dir=args.mask_dir)

    # Sanity check
    s = train_dataset[0]
    print("Train[0] image: ", s['image'].shape, "mask: ", s=['mask'].shape)
    print("Paths: ", s['img_path'], s['mask_path'])

    # Initializing the dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Initializing the model
    model = UNetLext(input_channels=1,
                     output_channels=1,
                     pretrained=False,      # Not needed yet
                     path_pretrained='',    #
                     restore_weights=False, #
                     path_weights='')       #

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    train_model(model, train_loader, val_loader, device)



if __name__ == '__main__':
    main()

