
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def build_dataloaders(
    data_dir,
    batch_size=128,
    num_workers=2,
    seed=42,
    download=False,
):
    """Build reproducible CIFAR-10 train, validation, and test loaders."""

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    # Separate dataset instances allow different transforms for train and validation.
    train_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=train_transform,
    )

    validation_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=download,
        transform=eval_transform,
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=download,
        transform=eval_transform,
    )

    # Reproduce the notebook's deterministic 45,000 / 5,000 split.
    indices = np.random.default_rng(seed).permutation(len(train_dataset))
    validation_indices = indices[:5000].tolist()
    training_indices = indices[5000:].tolist()

    train_subset = Subset(train_dataset, training_indices)
    validation_subset = Subset(validation_dataset, validation_indices)

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    validation_loader = DataLoader(
        validation_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return train_loader, validation_loader, test_loader, train_dataset.classes
