import torch
from torch import nn


def squared_l2_loss(prediction, target):
    return torch.sum((prediction - target) ** 2, dim=1).mean()


class FactorizedFrobeniusLoss(nn.Module):
    def forward(self, prediction, target, model, lambda_reg, **batch):
        data_loss = squared_l2_loss(prediction, target)
        reg_loss = model.frobenius_penalty()
        loss = data_loss + lambda_reg * reg_loss
        return {
            "loss": loss,
            "data_loss": data_loss,
            "reg_loss": reg_loss,
        }
