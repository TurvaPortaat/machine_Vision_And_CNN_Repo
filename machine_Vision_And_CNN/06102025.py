import torch
import torch.nn
from torch._C.cpp import nn
from torchvision import models

from data.SimpleCNN import optimizer

model = models.resnet18(pretrained=True)

params = model.parameters()

for param in params:
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 10)

##### Fine tuning
for param in params:
    if param == model.fc.in_features:
        param.requires_grad=True
    if "layer4" in param.name:
        param.requires_grad=True

params_to_opt = [p for p in model.parmeters() if p.require_grad]
optimizer = torch.optim.Adam(params_to_opt, lr=0.0001)  # play with this lr value with adam so you learn how it works best


print()