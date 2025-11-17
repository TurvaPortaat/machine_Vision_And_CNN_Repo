import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader


#CNN Architecture!
class SimpleCNN(nn.Module):
    def __init__(self):
        #super(SimpleCNN.self).__init__()
        # Kutsuu nn.Module-konstruktorin (pakollinen), että mm. parametrit rekisteröityvät oikein.
        super().__init__()  # HUOM: super(SimpleCNN.self).__init__() oli bugi

        # Oletus: syötekuva NCHW-muodossa: (N, 3, 32, 32)  = batch, kanavat, korkeus, leveys
        # input: 3*32*32 (CIFAR-10)

        # 1. konvoluutio: 3→32 kanavaa, 3x3 suodatin, padding=1
        # Spatiaalinen koko ei muutu kun padding=1 ja stride=1 (kaava alla).
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        # 2. konvoluutio: 32->64 kanavaa, 3x3, padding=1 (taas spatiaalinen koko säilyy ennen poolingia)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        # 2x2 maksipoolaus stride 2: puolittaa H ja W (pyöristys alaspäin)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # Kahden poolauksen jälkeen 32×32 → 16×16 → 8×8, kanavat = 64
        # Flattenoitu ominaisuusmäärä: 64 * 8 * 8
        self.fc1 = nn.Linear(in_features=64* 8* 8 , out_features=128)
        # Luokkien määrä CIFAR-10:ssä = 10
        self.fc2 = nn.Linear(in_features=128, out_features=10) # 10 classes

    def forward(self, x):
            # x shape alussa: (N, 3, 32, 32)

            # Konvoluutio 1: 3→32 kanavaa. Padding=1, kernel=3, stride=1 ⇒ H,W säilyvät.
            # H_out = floor((H + 2P − K)/S) + 1 = floor((32 + 2*1 − 3)/1) + 1 = 32
            x = self.conv1(x) # out size: (32, 32, 32) : ch, H, W  # (N, 32, 16, 16)
            x = F.relu(x)   # Epälineaarisuus: negatiiviset -> 0, muut ennallaan

            # Poolaus 1: 2x2, stride=2 ⇒ puolittaa spatiaalikoon
            x = self.pool(x) # out size: (32, 16, 16)  # (N, 32, 16, 16)
            # Konvoluutio 2: 32→64 kanavaa, spatiaalikoko säilyy (padding=1)
            x = self.conv2(x) # out size: (64 16, 16) # (N, 64, 16, 16)
            x = F.relu(x)
            # Poolaus 2: taas puolitus
            x=self.pool(x) # out size: (64, 8, 8) # (N, 64, 8, 8)

            # Tiheä kerros 1
            x = self.fc1(x) # (N, 128)
            x = F.relu(x)

            x = self.fc2(x) # (N, 10)
            return x


#--------------------------------
# Data + Subset
#--------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
])


full_dataset = datasets.CIFAR10(root='./data', train=True, transform=transform, download=True)

subset_size = 500
subset = torch.utils.data.Subset(full_dataset, range(subset_size))

train_loader = DataLoader(subset, batch_size=32, shuffle=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epoch = 10 #learning curve adjustment

for epoch in range(epoch):
    loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()



