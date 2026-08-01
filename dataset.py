import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import config

# Define transform globally so it can be reused in evaluate.py
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


def get_dataloaders():
    print("[*] Preparing Dataset...")

    try:
        full_dataset = datasets.ImageFolder(root=config.TRAIN_PATH, transform=transform)
    except FileNotFoundError:
        print(f"[!] Error: Cannot find Train folder at {config.TRAIN_PATH}")
        return None, None

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    print(f"[*] Dataset loaded successfully!")
    print(f"    - Training samples: {train_size}")
    print(f"    - Validation samples: {val_size}\n")

    return train_loader, val_loader