import numpy as np
import torch
from torchvision import datasets
import numpy
import matplotlib.pyplot as plt

cifar10_datasets = datasets.CIFAR10(root='./data', train=True, download=True)

# transform = transforms.Compose([
#      transform.ToTensor(),
# ])


#not all the pics, just 500!
# full_dataset = datasets.CIFAR10(root='./data', train=True, transform=transform, download=True)
subset_size = 500
# subset = torch.utils.data.Subset(full_dataset, range(blahblah)
cifar10_subset = torch.utils.data.Subset(cifar10_datasets, range(subset_size))

first = cifar10_subset[0]

print(first)
img = np.array(first[0])
plt.imshow(img)
plt.show()

