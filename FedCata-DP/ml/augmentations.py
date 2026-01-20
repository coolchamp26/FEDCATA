import torch
from torchvision import transforms

def get_transforms(split='train', input_size=224):
    """
    Returns transforms for 'train' or 'val'/'test'.
    Simulates mobile conditions and adds DP noise.
    """
    if split == 'train':
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),  # Resize to slightly larger
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            # Simulating DP noise / Mobile artifacts
            transforms.RandomAdjustSharpness(0.5, p=0.3),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])
