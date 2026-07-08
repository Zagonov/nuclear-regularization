from math import sqrt

import torch
from torch.utils.data import DataLoader, Dataset


class LinearDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs.float()
        self.targets = targets.float()

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, index):
        return {
            "input": self.inputs[index],
            "target": self.targets[index],
        }


def make_low_rank_matrix(n_features, rank, target_scale, generator):
    left = torch.randn(n_features, rank, generator=generator)
    right = torch.randn(rank, n_features, generator=generator)
    matrix = left @ right
    return target_scale * matrix / matrix.norm() * sqrt(n_features)


def make_split(n_samples, target_matrix, noise_std, generator):
    inputs = torch.randn(n_samples, target_matrix.shape[0], generator=generator)
    targets = inputs @ target_matrix.T
    if noise_std > 0:
        noise = torch.randn(targets.shape, generator=generator)
        targets = targets + noise_std * noise
    return LinearDataset(inputs, targets)


def build_dataloaders(dataset_config, dataloader_config, seed):
    generator = torch.Generator().manual_seed(seed)
    target_matrix = make_low_rank_matrix(
        n_features=dataset_config.n_features,
        rank=dataset_config.rank,
        target_scale=dataset_config.target_scale,
        generator=generator,
    )

    train_dataset = make_split(
        dataset_config.n_train,
        target_matrix,
        dataset_config.noise_std,
        generator,
    )
    test_dataset = make_split(
        dataset_config.n_test,
        target_matrix,
        dataset_config.noise_std,
        generator,
    )

    loader_generator = torch.Generator().manual_seed(seed)
    dataloaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=dataloader_config.batch_size,
            shuffle=True,
            num_workers=dataloader_config.num_workers,
            generator=loader_generator,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=dataloader_config.batch_size,
            shuffle=False,
            num_workers=dataloader_config.num_workers,
        ),
    }
    return dataloaders, target_matrix
