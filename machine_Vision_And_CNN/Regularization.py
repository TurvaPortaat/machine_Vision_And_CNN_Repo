import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Example size
IMG_SIZE = 224
# ChatGPT version:
class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64* (IMG_SIZE//4)*(IMG_SIZE//4), 128),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# Mitra's version:
#self.fc1 = nn.Linear(128, 64)
#self.dropout = nn.Dropout(p=0.5)

#def forward(self, x):
#    x = self.fc1(x)
#    x = F.relu(x)
#____________________________________
# The Weight decay

model = SmallCNN(num_classes=2)
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
# L2/decay

# Training regularization, Early stopping + LR-timing

def train_one_epoch():
    return 0.5  # example value

def validate():
    return 0.4
#_______________________________________

scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

best_val = float('inf')
patience, wait = 7, 0

for epoch in range(50):
    train_one_epoch()
    val_loss = validate()

    scheduler.step(val_loss)

    if val_loss < best_val - 1e-4:
        best_val = val_loss
        wait = 0
        torch.save(model.state_dict(),"best.pt")
    else:
        wait += 1
        if wait >=patience:
            print("Early stopping.")
            break