import os

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# One fixed split for the whole repository (same seed and algorithm as experiments/).
SPLIT_SEED = 1234


def get_transforms(augment=False):
    if augment:
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])


def split_indices(targets, seed=SPLIT_SEED):
    """Stratified 70/15/15 split that depends only on `targets` and `seed`.

    It has its own random generator, so building a model or drawing random numbers
    beforehand cannot change which images end up in the test set.
    """
    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)
    train, val, test = [], [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_train, n_val = int(0.7 * len(idx)), int(0.15 * len(idx))
        train.extend(idx[:n_train].tolist())
        val.extend(idx[n_train:n_train + n_val].tolist())
        test.extend(idx[n_train + n_val:].tolist())
    return train, val, test


def get_datasets(augment=True):
    """Return (train, val, test). `augment` only affects the training images."""
    train_data = datasets.EuroSAT(root=DATA_DIR, download=True,
                                  transform=get_transforms(augment=augment))
    eval_data = datasets.EuroSAT(root=DATA_DIR, download=True,
                                 transform=get_transforms(augment=False))
    train_idx, val_idx, test_idx = split_indices(train_data.targets)
    return (Subset(train_data, train_idx),
            Subset(eval_data, val_idx),
            Subset(eval_data, test_idx))


def get_dataloaders(batch_size=32, augment=True):
    train_set, val_set, test_set = get_datasets(augment=augment)
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=2),
        DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=2),
        DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2),
    )
