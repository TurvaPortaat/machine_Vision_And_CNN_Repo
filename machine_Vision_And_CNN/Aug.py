from idlelib.pyparse import trans

from torchvision import transforms

# Augmentation is "only for training data" keep other sets "clean"

transform_train = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
])

transform_val = transforms.Compose([
    transforms.ToTensor(),

])