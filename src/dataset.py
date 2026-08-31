"""Data loading: transforms + DataLoaders."""
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def find_split_dir():
    candidates = [Path("./data"), Path("../data")]
    data_dir = next(p for p in candidates if p.exists())
    sub = [d for d in data_dir.iterdir() if d.is_dir()]
    root = sub[0] if len(sub) == 1 else data_dir
    return root / "split"


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_loaders(batch_size=64):
    split_dir = find_split_dir()
    train_t = get_train_transform()
    eval_t = get_eval_transform()
    
    train_ds = datasets.ImageFolder(split_dir / "train", transform=train_t)
    val_ds   = datasets.ImageFolder(split_dir / "val",   transform=eval_t)
    test_ds  = datasets.ImageFolder(split_dir / "test",  transform=eval_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, train_ds.classes